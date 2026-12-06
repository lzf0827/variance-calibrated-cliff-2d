"""Evaluate the frozen ChEMBL 37 temporal benchmark using the JCIM model protocol."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

# cuBLAS requires this setting before its first CUDA operation in deterministic mode.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import psutil
import torch
from rapidfuzz.distance import Levenshtein
from rdkit import Chem
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physchem_delta import run_jcim_30targets as jcim
from physchem_delta import curate_chembl_temporal as curation
from physchem_delta import eval_opt13_modular as modular
from physchem_delta.curate_chembl_temporal import CACHE, CUT, END_YEAR, fingerprints, generic_graph, sha256
from physchem_delta.eval_jcim_step_a import _bates_granger_weight, _stratified_3fold_indices
from physchem_delta.eval_opt13_modular import _fit_kernel_bases, _train_yspace_modular
from physchem_delta.eval_plan_a import _fit_rbf_svr, _lfer_atom_matrix
from physchem_delta.eval_scaffold_robustness import _compute_murcko_scaffolds
from physchem_delta.metrics import compute_mae, compute_rmse
from physchem_delta.models import (
    _train_direct_mlp_with_inner_split,
    build_tier_matrices,
    compute_tanimoto_matrix,
    make_inner_split,
    run_tabular_baseline,
)

OUT = ROOT / "refine-logs" / "chembl_temporal_results"
FEATURE_CACHE = ROOT / "physchem_delta" / "feature_cache_chembl_temporal"
PILOT = "CHEMBL284_IC50"
SEEDS = (42, 43, 44)
FOLD_SEED = 42
PROTOCOL = 2
RBF, KERNEL, CAT, MLP, FILM = (
    "K_RBF_SVM", "K_Multi_SVR", "B1_CatBoost", "A1_Direct_MLP", "Y_FiLM_2DLFER",
)
COMPONENTS = {FILM: "FiLM", MLP: "DirectMLP", CAT: "CatBoost"}
CALIBRATIONS = ("OptW", "GroupOptW", "TimeOptW")
MODELS = (RBF, KERNEL, CAT, MLP, FILM, "E_Multi_FiLM", "E_Multi_FiLM_PriorN") + tuple(
    f"E_Multi_{name}_{method}" for name in COMPONENTS.values() for method in CALIBRATIONS
)
STRATA = ("s_lt_050", "s_050_lt_070", "s_ge_070")
STRATA_LABELS = ("s_max < 0.50", "0.50 ≤ s_max < 0.70", "s_max ≥ 0.70")
METRICS = {
    "rmse": "Overall RMSE", "cliff_rmse": "Cliff RMSE", "prospective_cliff_rmse": "Prospective cliff RMSE",
    "non_cliff_rmse": "Non-cliff RMSE", "mae": "MAE", "r2": "R²", "spearman": "Spearman ρ",
    "pair_direction_accuracy": "Cliff pair direction accuracy",
}
COMPARATORS = (RBF, KERNEL, "E_Multi_FiLM", "E_Multi_FiLM_OptW",
               "E_Multi_DirectMLP_TimeOptW", "E_Multi_CatBoost_TimeOptW")
FOCAL_MODELS = tuple(f"E_Multi_FiLM_{method}" for method in ("TimeOptW", "PriorN", "GroupOptW"))


@dataclass(frozen=True)
class Dataset:
    name: str
    digest: str
    smiles: list[str]
    y: np.ndarray
    year: np.ndarray
    document: np.ndarray
    train: np.ndarray
    test: np.ndarray
    cliff: np.ndarray
    prospective: np.ndarray
    potency: np.ndarray
    potency_scale: int


def manifest_targets():
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] and manifest["chembl_release"] == "ChEMBL_37"
    assert (manifest["t_cut"], manifest["last_document_year"]) == (CUT, END_YEAR)
    targets = {Path(row["csv"]).stem: row for row in manifest["selected"]}
    assert len(targets) == 10 and not {row["target_id"] for row in targets.values()}.intersection(
        manifest["moleculeace"]["excluded_targets"]
    )
    return targets


def load_dataset(name, entry):
    path = CACHE / entry["csv"]
    digest = sha256(path)
    if digest != entry["csv_sha256"]:
        raise ValueError(f"Stage 1 CSV digest differs for {name}")
    df = pd.read_csv(path, dtype={"y": str})
    y_decimal = [Decimal(value) for value in df["y"]]
    scale = 10 ** max(0, max(-value.as_tuple().exponent for value in y_decimal))
    year = df["first_year"].to_numpy(dtype=int)
    train = np.flatnonzero(df["split"] == "train")
    test = np.flatnonzero(df["split"] == "test")
    assert (train.size, test.size) == (entry["n_train"], entry["n_test"])
    assert train.size + test.size == len(df) and year[train].max() <= CUT < year[test].min()
    assert year[test].max() <= END_YEAR
    for column in ("smiles", "inchikey14"):
        assert not set(df[column].iloc[train]).intersection(df[column].iloc[test])
    return Dataset(name, digest, df["smiles"].tolist(), np.array(y_decimal, dtype=float), year,
                   df["document_chembl_id"].to_numpy(), train, test,
                   df["cliff_mol"].to_numpy(dtype=bool), df["cliff_prosp"].to_numpy(dtype=bool),
                   np.array([int(value * scale) for value in y_decimal], dtype=np.int64), scale)


def temporal_blocks(ds):
    """Split near the training-size quartiles, preferring complete years."""
    idx = ds.train[np.lexsort((ds.document[ds.train], ds.year[ds.train]))]
    years, documents = ds.year[idx], ds.document[idx]
    if any(len(set(rows)) != 1 for rows in pd.Series(years).groupby(documents).agg(list)):
        raise ValueError("A document has multiple first years")
    doc_cuts = np.flatnonzero(documents[1:] != documents[:-1]) + 1
    year_cuts = np.flatnonzero(years[1:] != years[:-1]) + 1
    candidates = year_cuts if year_cuts.size >= 3 else doc_cuts
    if candidates.size < 3:
        raise ValueError("TimeOptW requires four chronological document blocks")
    cuts = []
    low = 0
    for quartile in range(1, 4):
        available = candidates[low:candidates.size - (3 - quartile)]
        chosen = int(np.argmin(np.abs(available - idx.size * quartile / 4)))
        cuts.append(int(available[chosen]))
        low += chosen + 1
    return np.split(idx, cuts)


def temporal_folds(ds):
    blocks = temporal_blocks(ds)
    folds = [(np.concatenate(blocks[:i]), blocks[i]) for i in range(1, 4)]
    for train, validation in folds:
        assert ds.year[train].max() <= ds.year[validation].min()
        assert not set(ds.document[train]).intersection(ds.document[validation])
    return folds


def calibration_folds(ds, method):
    if method == "TimeOptW":
        return temporal_folds(ds)
    y = ds.y[ds.train]
    if method == "OptW":
        splits = _stratified_3fold_indices(y, seed=FOLD_SEED)
    else:
        groups = np.asarray(_compute_murcko_scaffolds([ds.smiles[i] for i in ds.train]))
        splits = list(GroupKFold(n_splits=3).split(y, y, groups=groups))
        assert all(not set(groups[tr]).intersection(groups[va]) for tr, va in splits)
    return [(ds.train[tr], ds.train[va]) for tr, va in splits]


def historical_measurements(ds, entry):
    records, backfills = [], []
    for relative_path, digest in entry["raw_pages"].items():
        path = CACHE / relative_path
        if sha256(path) != digest:
            raise ValueError(f"Stage 1 source digest differs for {path}")
        page = curation.read_json(path)
        if "activities" in page:
            records.extend(page["activities"])
        elif "documents" in page:
            backfills.append(relative_path)
        else:
            raise ValueError(f"Unexpected Stage 1 source page for {ds.name}: {path}")
    assert len(records) == entry["n_raw_activity_records"]
    return list(curation.historical_records(records, backfills))


def historical_fit_labels(ds, train, records):
    """Use only measurements published by the last training year of this fold."""
    cutoff = int(ds.year[train].max())
    available = [record for record in records if record["document_year"] <= cutoff]
    target, endpoint = ds.name.split("_")
    # Historical inputs already have years, including any Stage 1 backfills.
    rows, _, document_paths = curation.curate(available, target, endpoint)
    assert not document_paths and all(row["split"] == "train" for row in rows)
    labels = {row["smiles"]: row for row in rows}
    fit_y = ds.y.copy()
    for i in train:
        row = labels[ds.smiles[i]]
        assert (row["first_year"], row["document_chembl_id"]) == (ds.year[i], ds.document[i])
        fit_y[i] = float(row["y"])
    return fit_y, len(rows) - train.size


def frozen_fit_labels(ds, train, fold):
    """Restore the audited fold-year labels from sparse changes to the 2020 labels."""
    train_digest = hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()
    if (fold["train_index_sha256"], fold["last_training_year"]) != (
            train_digest, int(ds.year[train].max())):
        raise ValueError(f"Frozen TimeOptW fold does not match {ds.name}")
    fit_y = ds.y.copy()
    for index, label in fold["label_changes"]:
        if index not in train or not np.isfinite(label):
            raise ValueError(f"Invalid frozen TimeOptW label for {ds.name}, row {index}")
        fit_y[index] = label
    label_digest = hashlib.sha256(fit_y[train].astype('<f8').tobytes()).hexdigest()
    if label_digest != fold["fit_label_sha256"]:
        raise ValueError(f"Frozen TimeOptW label digest differs for {ds.name}")
    return fit_y, fold["historical_only_roster_rows"]


def load_features(ds):
    FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    with patch.object(jcim, "_cache_2d_dir", return_value=FEATURE_CACHE):
        return jcim.extract_or_load_2d_features(f"{ds.name}_{ds.digest}", ds.smiles)


def configure_runtime():
    cuda = torch.cuda.is_available()
    torch.use_deterministic_algorithms(True)
    device = torch.cuda.get_device_name(0) if cuda else "CPU"
    print(f"CUDA available={cuda}, device={device}", flush=True)
    return device


def record_cuda_peak(profile):
    if profile is not None and torch.cuda.is_available():
        for key, current in (("peak_cuda_allocated_mib", torch.cuda.max_memory_allocated()),
                             ("peak_cuda_reserved_mib", torch.cuda.max_memory_reserved())):
            profile[key] = max(profile.get(key, 0.0), current / (1024 ** 2))


def film_fit(feats, graphs, atoms, y, train, inner_train, inner_validation, query, seed):
    """Reuse identical early-stopping pair inputs inside this one model fit."""
    predict = modular._predict_pair_yspace

    def once(function):
        values = []

        def compute(*args, **kwargs):
            if not values:
                values.append(function(*args, **kwargs))
            return values[0]

        return compute

    static_inputs = {name: once(getattr(modular, name)) for name in (
        "compute_tanimoto_matrix", "_select_topk_anchors", "_build_modular_pair_features",
    )}

    def predict_with_validation_cache(model, variant, features, bundle, lfer, queries, anchors, *args, **kwargs):
        inputs = (model, variant, features, bundle, lfer, queries, anchors, *args)
        if queries is inner_validation and anchors is inner_train:
            with patch.multiple(modular, **static_inputs):
                return predict(*inputs, **kwargs)
        return predict(*inputs, **kwargs)

    with patch.object(modular, "_predict_pair_yspace", new=predict_with_validation_cache):
        return _train_yspace_modular(FILM, feats, graphs, atoms, y, train, inner_train, inner_validation, query, seed=seed)


def fit_neural(feats, lfer_atoms, y, train, query, seed, components, profile=None):
    relative_train, relative_validation = make_inner_split(y[train], seed=seed, val_frac=0.15)
    inner_train, inner_validation = train[relative_train], train[relative_validation]
    assert np.array_equal(np.sort(np.r_[inner_train, inner_validation]), np.sort(train))
    assert not np.intersect1d(train, query).size
    predictions = {}
    if MLP in components:
        bundle = build_tier_matrices(feats, tier="2d", fit_idx=inner_train)
        predictions[MLP] = _train_direct_mlp_with_inner_split(
            bundle.x_mol, y, train, relative_train, relative_validation, query, seed=seed,
        )["y_pred_test"]
        record_cuda_peak(profile)
        del bundle
    if FILM in components:
        graphs = [{"x_cont": np.zeros((1, 3), dtype=np.float32)}] * len(y)
        predictions[FILM] = film_fit(
            feats, graphs, lfer_atoms, y, train, inner_train, inner_validation, query, seed,
        )["y_pred_test"]
        record_cuda_peak(profile)
    return predictions, inner_train, inner_validation


def fit_catboost(feats, y, train, query, seed):
    from catboost import CatBoostRegressor

    # Keep the existing estimator and hyperparameters while suppressing its disk logs.
    with patch("catboost.CatBoostRegressor", side_effect=lambda **kwargs: CatBoostRegressor(
        **kwargs, allow_writing_files=False,
    )):
        return run_tabular_baseline("B1_ECFP_Chiral_CatBoost", feats, y, train, query, seed=seed)["y_pred_test"]


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def calibrate(ds, feats, lfer_atoms, method, components=tuple(COMPONENTS), entry=None, profile=None):
    oof = {key: np.full(ds.y.shape, np.nan) for key in (KERNEL, *components)}
    evidence = {}
    frozen = entry.get("timeoptw_folds") if method == "TimeOptW" else None
    records = historical_measurements(ds, entry) if method == "TimeOptW" and frozen is None else None
    for fold, (train, validation) in enumerate(calibration_folds(ds, method), 1):
        start = time.perf_counter()
        label = f"{ds.name} {method} fold {fold} ({len(train)} -> {len(validation)})"
        assert np.isin(np.r_[train, validation], ds.train).all()
        assert not np.intersect1d(train, validation).size
        assert np.isnan(oof[KERNEL][validation]).all()
        fit_y = ds.y
        if frozen is not None:
            fit_y, historical_only = frozen_fit_labels(ds, train, frozen[fold - 1])
        elif records is not None:
            fit_y, historical_only = historical_fit_labels(ds, train, records)
        if method == "TimeOptW":
            evidence[f"{method}_fold{fold}_historical_only_count"] = np.array(historical_only)
        evidence[f"{method}_fold{fold}_fit_y"] = fit_y[train]
        _, oof[KERNEL][validation] = _fit_kernel_bases(feats, fit_y, train, validation)
        print(f"{label} kernel ready at {time.perf_counter() - start:.1f}s", flush=True)
        if CAT in components:
            oof[CAT][validation] = fit_catboost(feats, fit_y, train, validation, FOLD_SEED)
            print(f"{label} CatBoost ready at {time.perf_counter() - start:.1f}s", flush=True)
        predictions, inner_tr, inner_va = fit_neural(
            feats, lfer_atoms, fit_y, train, validation, FOLD_SEED, components, profile,
        )
        for model, values in predictions.items():
            oof[model][validation] = values
        for key, idx in (("train", train), ("validation", validation), ("inner_train", inner_tr), ("inner_validation", inner_va)):
            evidence[f"{method}_fold{fold}_{key}"] = idx
        release_memory()
        print(f"{label} completed in {time.perf_counter() - start:.1f}s", flush=True)

    covered = np.flatnonzero(np.isfinite(oof[KERNEL]))
    expected = np.concatenate(temporal_blocks(ds)[1:]) if method == "TimeOptW" else ds.train
    assert np.array_equal(covered, np.sort(expected))
    evidence[f"{method}_oof_idx"] = covered
    for model, values in oof.items():
        assert np.array_equal(np.flatnonzero(np.isfinite(values)), covered)
        evidence[f"{method}_oof_{model}"] = values[covered]
    weights = {model: _bates_granger_weight(ds.y[covered], oof[KERNEL][covered], oof[model][covered])
               for model in components}
    return weights, evidence


def mix(base, candidate, weight):
    return (1.0 - weight) * base + weight * candidate


def prospective_pairs_and_smax(ds, feats):
    """Enumerate all train-test pairs under the audited MoleculeACE v2.0.1 rule."""
    mols = [Chem.MolFromSmiles(smi) for smi in ds.smiles]
    whole = fingerprints(mols, size=1024)
    generic = fingerprints([generic_graph(mol) for mol in mols], size=1024)
    lengths = np.array([len(smi) for smi in ds.smiles])
    right = ds.train
    max_sim, test_pairs, train_pairs = [], [], []
    for start in range(0, ds.test.size, 256):
        left = ds.test[start:start + 256]
        max_sim.append(compute_tanimoto_matrix(feats.ecfp_chiral[left], feats.ecfp_chiral[right]).max(axis=1))
        eligible = np.abs(ds.potency[left, None] - ds.potency[right]) > ds.potency_scale
        matched = eligible & ((compute_tanimoto_matrix(whole[left], whole[right]) >= 0.90) |
                              (compute_tanimoto_matrix(generic[left], generic[right]) >= 0.90))
        cutoff = np.maximum(lengths[left, None], lengths[right]) // 10
        plausible = np.abs(lengths[left, None] - lengths[right]) <= cutoff
        for i, j in np.argwhere(eligible & ~matched & plausible):
            matched[i, j] = Levenshtein.distance(ds.smiles[left[i]], ds.smiles[right[j]],
                                                  score_cutoff=int(cutoff[i, j])) <= cutoff[i, j]
        i, j = np.nonzero(matched)
        test_pairs.append(i + start)
        train_pairs.append(right[j])
    test_pair = np.concatenate(test_pairs)
    assert np.array_equal(np.unique(test_pair), np.flatnonzero(ds.prospective[ds.test]))
    return np.concatenate(max_sim), test_pair, np.concatenate(train_pairs)


def score_predictions(data, model):
    y = data["y_test"]
    cliff, prospective, s = data["cliff"], data["prospective"], data["s_max"]
    masks = similarity_masks(s)
    pair = data["pair_test_position"]
    anchor_y = data["pair_train_y"]
    true_direction = np.sign(y[pair] - anchor_y)
    scores = []
    for pred in data[model]:
        row = {
            "rmse": compute_rmse(y, pred), "cliff_rmse": compute_rmse(y[cliff], pred[cliff]),
            "prospective_cliff_rmse": compute_rmse(y[prospective], pred[prospective]),
            "non_cliff_rmse": compute_rmse(y[~cliff], pred[~cliff]), "mae": compute_mae(y, pred),
            "r2": float(r2_score(y, pred)), "spearman": float(spearmanr(y, pred).statistic),
            "pair_direction_accuracy": float(np.mean(np.sign(pred[pair] - anchor_y) == true_direction)),
        }
        for key, mask in zip(STRATA, masks):
            row[f"{key}_rmse"] = compute_rmse(y[mask], pred[mask]) if mask.any() else None
        scores.append(row)
    return scores


def similarity_masks(s):
    return s < 0.50, (s >= 0.50) & (s < 0.70), s >= 0.70


def verify_saved_predictions(ds, data, result):
    for name, expected in (("seeds", SEEDS), ("train_idx", ds.train), ("test_idx", ds.test),
                           ("y_train", ds.y[ds.train]), ("y_test", ds.y[ds.test]),
                           ("cliff", ds.cliff[ds.test]), ("prospective", ds.prospective[ds.test])):
        np.testing.assert_array_equal(data[name], expected)
    for method in CALIBRATIONS:
        splits = calibration_folds(ds, method)
        covered = np.sort(np.concatenate([validation for _, validation in splits]))
        np.testing.assert_array_equal(data[f"{method}_oof_idx"], covered)
        for j, (train, validation) in enumerate(splits, 1):
            prefix = f"{method}_fold{j}"
            np.testing.assert_array_equal(data[f"{prefix}_train"], train)
            np.testing.assert_array_equal(data[f"{prefix}_validation"], validation)
            np.testing.assert_array_equal(np.sort(np.r_[data[f"{prefix}_inner_train"],
                                                         data[f"{prefix}_inner_validation"]]), np.sort(train))
        for model, component in COMPONENTS.items():
            weight = _bates_granger_weight(ds.y[covered], data[f"{method}_oof_{KERNEL}"], data[f"{method}_oof_{model}"])
            assert np.isclose(weight, result["weights"][method][model], atol=1e-13, rtol=0)
            np.testing.assert_array_equal(data[f"E_Multi_{component}_{method}"],
                                          mix(data[KERNEL], data[model], result["weights"][method][model]))
    np.testing.assert_array_equal(data["E_Multi_FiLM"], mix(data[KERNEL], data[FILM], 0.5))
    np.testing.assert_array_equal(data["E_Multi_FiLM_PriorN"], mix(data[KERNEL], data[FILM], result["w_prior"]))


def checkpoint_paths(name):
    folder = OUT / "per_target"
    return folder / f"{name}_temporal.json", folder / f"{name}_temporal_preds.npz"


def load_checkpoint(name, entry):
    json_path, npz_path = checkpoint_paths(name)
    if not (json_path.is_file() and npz_path.is_file()):
        return None
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    if (saved["protocol"], saved["csv_sha256"], saved["seeds"], saved["fold_seed"]) != (
        PROTOCOL, entry["csv_sha256"], list(SEEDS), FOLD_SEED,
    ) or saved["preds_sha256"] != sha256(npz_path) or set(saved["metrics"]) != set(MODELS):
        raise ValueError(f"Checkpoint does not match the protocol or prediction digest for {name}")
    return saved


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def evaluate_target(name, entry, device):
    t0 = time.perf_counter()
    ds = load_dataset(name, entry)
    feats = load_features(ds)
    lfer_atoms = _lfer_atom_matrix(feats)
    print(f"{name} features ready in {time.perf_counter() - t0:.1f}s", flush=True)
    weights, profile = {}, {"peak_cuda_allocated_mib": 0.0, "peak_cuda_reserved_mib": 0.0}
    data = {"y_train": ds.y[ds.train], "train_idx": ds.train, "test_idx": ds.test, "y_test": ds.y[ds.test],
            "cliff": ds.cliff[ds.test], "prospective": ds.prospective[ds.test], "seeds": np.array(SEEDS)}
    for method in CALIBRATIONS:
        weights[method], evidence = calibrate(ds, feats, lfer_atoms, method, entry=entry, profile=profile)
        data.update(evidence)

    pred_rbf = _fit_rbf_svr(feats.ecfp_chiral, ds.y, ds.train, ds.test)
    _, pred_kernel = _fit_kernel_bases(feats, ds.y, ds.train, ds.test)
    data[RBF] = np.tile(pred_rbf, (len(SEEDS), 1))
    data[KERNEL] = np.tile(pred_kernel, (len(SEEDS), 1))
    for model in COMPONENTS:
        data[model] = np.empty_like(data[KERNEL])
    for i, seed in enumerate(SEEDS):
        start = time.perf_counter()
        data[CAT][i] = fit_catboost(feats, ds.y, ds.train, ds.test, seed)
        neural, inner_tr, inner_va = fit_neural(feats, lfer_atoms, ds.y, ds.train, ds.test, seed, (MLP, FILM), profile)
        for model, values in neural.items():
            data[model][i] = values
        data[f"test_seed{seed}_inner_train"] = inner_tr
        data[f"test_seed{seed}_inner_validation"] = inner_va
        release_memory()
        print(f"{name} test seed {seed} {time.perf_counter() - start:.1f}s", flush=True)

    prior = 0.5 * ds.train.size / (ds.train.size + 1000)
    data["E_Multi_FiLM"] = mix(data[KERNEL], data[FILM], 0.5)
    data["E_Multi_FiLM_PriorN"] = mix(data[KERNEL], data[FILM], prior)
    for method in CALIBRATIONS:
        for model, component in COMPONENTS.items():
            data[f"E_Multi_{component}_{method}"] = mix(data[KERNEL], data[model], weights[method][model])
    assert all(np.isfinite(data[model]).all() for model in MODELS)

    smax, pair_test, pair_train = prospective_pairs_and_smax(ds, feats)
    assert np.isclose(np.median(smax), entry["test_to_train_median_s_max"], rtol=0, atol=1e-7)
    data.update(s_max=smax, pair_test_position=pair_test, pair_train_idx=pair_train, pair_train_y=ds.y[pair_train])
    json_path, npz_path = checkpoint_paths(name)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(npz_path)
    peak_working_set = getattr(psutil.Process().memory_info(), "peak_wset", None)
    result = {
        "target": name, "protocol": PROTOCOL, "csv_sha256": ds.digest, "preds_sha256": sha256(npz_path),
        "seeds": list(SEEDS), "fold_seed": FOLD_SEED, "device": device,
        "n_train": int(ds.train.size), "n_test": int(ds.test.size), "n_test_cliff": int(data["cliff"].sum()),
        "n_prosp_cliff": int(data["prospective"].sum()), "n_prosp_pairs": int(pair_test.size),
        "w_prior": prior, "weights": weights,
        "time_fit_labels": [{
            "fold": i, "changed_from_frozen_2020": int(np.count_nonzero(
                data[f"TimeOptW_fold{i}_fit_y"] != ds.y[data[f"TimeOptW_fold{i}_train"]]
            )), "historical_only_roster_rows": int(data[f"TimeOptW_fold{i}_historical_only_count"]),
        } for i in range(1, 4)],
        "time_blocks": [{"n": int(b.size), "first_year": int(ds.year[b].min()), "last_year": int(ds.year[b].max()),
                         "n_documents": len(set(ds.document[b]))} for b in temporal_blocks(ds)],
        "metrics": {model: score_predictions(data, model) for model in MODELS},
        "elapsed_sec": time.perf_counter() - t0,
        "peak_process_working_set_mib": None if peak_working_set is None else peak_working_set / (1024 ** 2),
        **profile,
    }
    write_json(json_path, result)
    print(f"{name} checkpoint verified and saved in {result['elapsed_sec']:.1f}s", flush=True)
    return result


def summarize(entries):
    rows, weights, targets = [], [], []
    squared_errors = {model: np.zeros((len(STRATA), len(SEEDS))) for model in MODELS}
    directions = {model: np.zeros(len(SEEDS), dtype=np.int64) for model in MODELS}
    molecule_count = np.zeros(len(STRATA), dtype=np.int64)
    for name, entry in entries.items():
        result = load_checkpoint(name, entry)
        if result is None:
            raise RuntimeError(f"Missing completed checkpoint for {name}")
        ds = load_dataset(name, entry)
        with np.load(checkpoint_paths(name)[1]) as data:
            verify_saved_predictions(ds, data, result)
            masks = similarity_masks(data["s_max"])
            counts = [int(mask.sum()) for mask in masks]
            assert sum(counts) == result["n_test"]
            molecule_count += counts
            targets.append({key: result[key] for key in ("target", "n_train", "n_test", "n_test_cliff",
                            "n_prosp_cliff", "n_prosp_pairs", "time_blocks", "time_fit_labels")})
            weights.append({"target": name, "w_prior": result["w_prior"], "weights": result["weights"]})
            y = data["y_test"]
            pair, anchor = data["pair_test_position"], data["pair_train_y"]
            for model in MODELS:
                scores = score_predictions(data, model)
                assert scores == result["metrics"][model], f"Metric mismatch for {name} {model}"
                metrics = pd.DataFrame(scores).mean().to_dict()
                rows.append({"target": name, "model": model, "n_train": result["n_train"], "n_test": len(y),
                             "n_test_cliff": result["n_test_cliff"], "n_prosp_cliff": result["n_prosp_cliff"],
                             "n_prosp_pairs": len(pair), **{f"{key}_n": n for key, n in zip(STRATA, counts)}, **metrics})
                preds = data[model]
                for i, mask in enumerate(masks):
                    squared_errors[model][i] += np.square(preds[:, mask] - y[mask]).sum(axis=1)
                directions[model] += (np.sign(preds[:, pair] - anchor) == np.sign(y[pair] - anchor)).sum(axis=1)

    summary = pd.DataFrame(rows)
    assert len(targets) == 10 and int(molecule_count.sum()) == 11776
    assert sum(target["n_train"] for target in targets) == 51604
    leaderboard, similarity, comparisons = {}, {}, []
    for model in MODELS:
        subset = summary[summary["model"] == model]
        leaderboard[model] = {key: {"mean": float(subset[key].mean()), "sd": float(subset[key].std(ddof=1))}
                              for key in METRICS}
        similarity[model] = {}
        for i, key in enumerate(STRATA):
            values = subset[f"{key}_rmse"].dropna()
            pooled = np.sqrt(squared_errors[model][i] / molecule_count[i])
            similarity[model][key] = {
                "n_molecules": int(molecule_count[i]), "n_targets": len(values),
                "pooled_rmse_by_seed": pooled.tolist(), "pooled_rmse": float(pooled.mean()),
                "pooled_joint_rmse": float(np.sqrt(np.square(pooled).mean())),
                "target_mean_rmse": float(values.mean()), "target_sd_rmse": float(values.std(ddof=1)),
            }
        leaderboard[model]["pair_direction_accuracy"]["pooled_by_seed"] = (
            directions[model] / sum(target["n_prosp_pairs"] for target in targets)
        ).tolist()

    lower_better = ("rmse", "cliff_rmse", "prospective_cliff_rmse", "non_cliff_rmse", "mae")
    for metric in METRICS:
        wide = summary.pivot(index="target", columns="model", values=metric).reindex(entries)
        assert not wide.isna().any().any()
        for model in FOCAL_MODELS:
            for comparator in COMPARATORS:
                direction = 1 if metric in lower_better else -1
                stats = jcim._cross_target_stats(direction * wide, model, comparator)
                if direction == -1:
                    stats["mean_diff"] *= -1
                    stats["median_diff"] *= -1
                    stats["ci95_lo"], stats["ci95_hi"] = -stats["ci95_hi"], -stats["ci95_lo"]
                diffs = (wide[model] - wide[comparator]).to_dict()
                comparisons.append({"metric": metric, "model": model, "comparator": comparator,
                                    **stats, "target_differences": diffs})

    film_weights = pd.DataFrame([{"w_prior": row["w_prior"], **{
        key: row["weights"][method][FILM] for key, method in zip(("w_opt", "w_group", "w_time"), CALIBRATIONS)
    }} for row in weights])
    result = {
        "protocol": PROTOCOL, "seeds": list(SEEDS), "fold_seed": FOLD_SEED,
        "paired_tests": {"alternative": "two-sided", "bootstrap_replicates": 5000, "bootstrap_seed": 42,
                         "p_values": "unadjusted", "difference": "model minus comparator", "ci": "paired mean difference"},
        "aggregation": {"target": "mean of the three seed metrics", "cross_target_sd_ddof": 1,
                        "pooled_rmse": "mean of RMSEs computed across all molecules in a stratum for each seed",
                        "pooled_joint_rmse": "RMSE across all seed-by-molecule errors in a stratum",
                        "direction": "sign(predicted test pChEMBL minus actual training pChEMBL); a predicted zero is incorrect",
                        "time_fit": "fit labels as of last training year per fold; weights use frozen 2020 OOF labels and roster"},
        "targets": targets, "weights": weights, "film_weight_mean": film_weights.mean().to_dict(),
        "film_weight_sd": film_weights.std(ddof=1).to_dict(), "leaderboard": leaderboard,
        "similarity_strata": similarity, "comparisons": comparisons,
    }
    csv = OUT / "summary_metrics.csv"
    tmp = csv.with_suffix(".csv.tmp")
    summary.to_csv(tmp, index=False)
    tmp.replace(csv)
    write_json(OUT / "cross_target_stats.json", result)
    write_report(result)


def write_report(result):
    def table(headers, rows):
        return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]

    def section(title):
        return [f"## {title}", ""]

    leaderboard, similarity = result["leaderboard"], result["similarity_strata"]
    order = sorted(MODELS, key=lambda model: leaderboard[model]["prospective_cliff_rmse"]["mean"])
    lines = ["# ChEMBL 37 temporal external benchmark", "",
             "10 targets, 51,604 training molecules first reported through 2020, and 11,776 test molecules first reported in 2021–2025. "
             "Metrics are averaged over seeds 42, 43, and 44 within each target. The cross-target SD uses the sample standard deviation.", "",
             "TimeOptW uses the frozen cohort and calibrates against the frozen 2020 historical labels. "
             "Each model fitted inside a TimeOptW fold uses only potency measurements through that fold’s last training year. "
             "The roster was curated through 2020, so historical molecules removed by the 2020 curation can be absent from early folds. "
             "Fold-level counts are recorded under `time_fit_labels` in `cross_target_stats.json`.", "",
             "The direction metric counts all qualifying train–test cliff pairs under the audited MoleculeACE v2.0.1 definition "
             "and checks the predicted test direction relative to the observed train potency. A zero predicted direction counts as incorrect.", ""]
    lines += section("Model leaderboard")
    lines += table(("Model", *METRICS.values()), [
        (model, *(f"{leaderboard[model][metric]['mean']:.4f} ± {leaderboard[model][metric]['sd']:.4f}" for metric in METRICS))
        for model in order
    ])
    lines += section("FiLM mixing weights")
    weight_rows = [(row["target"], f"{row['w_prior']:.6f}",
                   *(f"{row['weights'][method][FILM]:.6f}" for method in CALIBRATIONS)) for row in result["weights"]]
    weight_rows.append(("Mean ± SD", *(f"{avg:.6f} ± {result['film_weight_sd'][key]:.6f}"
                                         for key, avg in result["film_weight_mean"].items())))
    lines += table(("Target", "w_prior", "w_opt", "w_group", "w_time"), weight_rows)
    lines += section("Similarity strata")
    lines += ["Each cell shows pooled RMSE / mean target RMSE ± target SD. Pooled RMSE is calculated for each seed "
              "over every molecule in the stratum and then averaged over the three seeds.", ""]
    lines += table(("Model", *(f"{label} (n={similarity[order[0]][key]['n_molecules']})"
                                for key, label in zip(STRATA, STRATA_LABELS))), [
        (model, *(f"{row['pooled_rmse']:.4f} / {row['target_mean_rmse']:.4f} ± {row['target_sd_rmse']:.4f}"
                  for row in similarity[model].values())) for model in order
    ])
    lines += section("Paired comparisons")
    lines += ["Each comparison uses ten paired target means, a two-sided Wilcoxon signed-rank test, "
              "and 5,000 bootstrap resamples of the target differences. P-values are unadjusted. Differences are model minus comparator.", ""]
    for metric, label in METRICS.items():
        lines += [f"### {label}", ""]
        lines += table(("Model", "Comparator", "W/T/L", "Mean Δ", "95% CI", "p"), [
            (row["model"], row["comparator"], f"{row['wins']}/{row['ties']}/{row['losses']}",
             f"{row['mean_diff']:+.6f}", f"[{row['ci95_lo']:+.6f}, {row['ci95_hi']:+.6f}]", f"{row['p_value']:.9g}")
            for row in result["comparisons"] if row["metric"] == metric
        ])
    (OUT / "benchmark_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=manifest_targets())
    parser.add_argument("--summarize", action="store_true", help="Recompute the report from completed checkpoints")
    args = parser.parse_args()
    entries = manifest_targets()
    if args.summarize:
        summarize(entries)
        return
    selected = [args.target] if args.target else [PILOT, *[name for name in entries if name != PILOT]]
    device = configure_runtime()
    with threadpool_limits(limits=4, user_api="blas"):
        for name in selected:
            if load_checkpoint(name, entries[name]):
                print(f"{name} verified checkpoint, skipping", flush=True)
                continue
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            evaluate_target(name, entries[name], device)
            release_memory()
    if args.target is None:
        summarize(entries)


if __name__ == "__main__":
    main()
