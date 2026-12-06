"""Verify the frozen ChEMBL data, temporal folds, and model label isolation."""

import csv
import io
import math
import re
import unittest
from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem, RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physchem_delta import eval_chembl_temporal as benchmark
from physchem_delta.curate_chembl_temporal import (
    ACE_TARGETS, CACHE, CANDIDATES, CUT, END_YEAR, FIELDS, MINIMUMS, N_TARGETS, RELEASE,
    curate, historical_records, label_cliffs, read_json, sha256,
)

RAW_CACHE_PRESENT = (CACHE / 'raw').is_dir()


class TemporalLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        RDLogger.DisableLog('rdApp.warning')
        cls.manifest = read_json(CACHE / 'manifest.json')
        cls.datasets = []
        for target in cls.manifest['selected']:
            with (CACHE / target['csv']).open(encoding='utf-8', newline='') as handle:
                reader = csv.DictReader(handle)
                cls.datasets.append((target, tuple(reader.fieldnames), list(reader)))

    def test_release_and_candidate_order(self):
        manifest = self.manifest
        self.assertIs(manifest['complete'], True)
        self.assertEqual(manifest['chembl_release'], RELEASE)
        self.assertEqual(manifest['t_cut'], CUT)
        self.assertEqual(manifest['last_document_year'], END_YEAR)
        self.assertEqual(manifest['minimums'], MINIMUMS)
        screened = manifest['screened']
        self.assertEqual([entry['target_id'] for entry in screened],
                         [row[0] for row in CANDIDATES[:len(screened)]])
        self.assertEqual(manifest['not_screened_after_selection'], [row[0] for row in CANDIDATES[len(screened):]])
        self.assertEqual(screened[-1]['status'], 'selected')
        self.assertEqual([entry['target_id'] for entry in screened if entry['status'] == 'selected'],
                         [entry['target_id'] for entry in manifest['selected']])
        for entry, (_, endpoints, _) in zip(screened, CANDIDATES):
            with self.subTest(target=entry['target_id']):
                attempts = entry['endpoint_attempts']
                self.assertEqual([attempt['endpoint'] for attempt in attempts], list(endpoints[:len(attempts)]))
                for attempt in attempts:
                    expected = [f'{field}={attempt[field]} < {minimum}'
                                for field, minimum in MINIMUMS.items() if attempt[field] < minimum]
                    self.assertEqual(attempt['rejection_reasons'], expected)
                if entry['status'] == 'selected':
                    self.assertEqual((entry['organism'], entry['target_type']), ('Homo sapiens', 'SINGLE PROTEIN'))
                    self.assertFalse(attempts[-1]['rejection_reasons'])
                    self.assertTrue(all(attempt['rejection_reasons'] for attempt in attempts[:-1]))
                    selected = next(item for item in manifest['selected'] if item['target_id'] == entry['target_id'])
                    self.assertEqual(selected['endpoint'], attempts[-1]['endpoint'])
                else:
                    self.assertTrue(entry['rejection_reasons'])
                    self.assertTrue(all(attempt['rejection_reasons'] for attempt in attempts))

    def test_no_moleculeace_target_overlap(self):
        ids = {target['target_id'] for target, _, _ in self.datasets}
        self.assertEqual(len(self.datasets), N_TARGETS)
        self.assertEqual(len(ids), N_TARGETS)
        self.assertEqual(self.manifest['moleculeace']['n_datasets'], 30)
        self.assertEqual(self.manifest['moleculeace']['n_unique_targets'], 29)
        self.assertEqual(self.manifest['moleculeace']['cliff_version'], 'v2.0.1')
        self.assertEqual(set(self.manifest['moleculeace']['excluded_targets']), ACE_TARGETS)
        self.assertFalse(ids & ACE_TARGETS)

    def test_year_cutoff_and_document_ids(self):
        for target, fields, rows in self.datasets:
            with self.subTest(target=target['target_id']):
                self.assertEqual(fields, FIELDS)
                self.assertEqual({row['split'] for row in rows}, {'train', 'test'})
                train = [int(row['first_year']) for row in rows if row['split'] == 'train']
                test = [int(row['first_year']) for row in rows if row['split'] == 'test']
                self.assertLessEqual(max(train), CUT)
                self.assertGreater(min(test), CUT)
                self.assertLessEqual(max(test), END_YEAR)
                self.assertEqual([min(train), max(train)], target['train_year_range'])
                self.assertEqual([min(test), max(test)], target['test_year_range'])
                years_by_document = defaultdict(set)
                for row in rows:
                    document = row['document_chembl_id']
                    self.assertRegex(document, r'^CHEMBL\d+$')
                    years_by_document[document].add(row['first_year'])
                self.assertTrue(all(len(years) == 1 for years in years_by_document.values()))

    def test_zero_canonical_smiles_and_inchikey14_overlap(self):
        for target, _, rows in self.datasets:
            with self.subTest(target=target['target_id']):
                canonical = defaultdict(set)
                connectivity = defaultdict(set)
                for row in rows:
                    mol = Chem.MolFromSmiles(row['smiles'])
                    self.assertIsNotNone(mol, row['smiles'])
                    smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                    key = Chem.MolToInchiKey(mol).split('-')[0]
                    self.assertEqual(smiles, row['smiles'])
                    self.assertTrue(re.fullmatch(r'[A-Z]{14}', key), key)
                    self.assertEqual(key, row['inchikey14'])
                    canonical[row['split']].add(smiles)
                    connectivity[row['split']].add(key)
                self.assertFalse(canonical['train'] & canonical['test'])
                self.assertFalse(connectivity['train'] & connectivity['test'])
                self.assertEqual(sum(map(len, canonical.values())), len(rows))

    def test_finite_y(self):
        for target, _, rows in self.datasets:
            with self.subTest(target=target['target_id']):
                self.assertTrue(all(math.isfinite(float(row['y'])) for row in rows))

    @unittest.skipUnless(RAW_CACHE_PRESENT, 'requires the original ChEMBL response cache')
    def test_training_rows_bit_identical_with_raw_truncated_at_2020(self):
        def training_bytes(rows):
            stream = io.StringIO(newline='')
            fields = ('smiles', 'y', 'first_year', 'document_chembl_id', 'inchikey14', 'split')
            csv.writer(stream).writerows([row[field] for field in fields] for row in rows
                                         if row['split'] == 'train')
            return stream.getvalue().encode('utf-8')

        excluded_measurements = 0
        for target, _, saved_rows in self.datasets:
            target_id, endpoint = target['target_id'], target['endpoint']
            with self.subTest(target=target_id):
                records = []
                for path in target['raw_pages']:
                    records.extend(read_json(CACHE / path).get('activities', []))
                self.assertEqual(len(records), target['n_raw_activity_records'])
                full, audit, document_paths = curate(records, target_id, endpoint)
                truncated = list(historical_records(records, document_paths))
                self.assertTrue(all(record['document_year'] <= 2020 for record in truncated))
                cutoff_only, _, _ = curate(truncated, target_id, endpoint)
                excluded_measurements += audit.get('post_cutoff_measurements_excluded_from_training_aggregation', 0)
                self.assertEqual(training_bytes(cutoff_only), training_bytes(full))
                self.assertEqual(training_bytes(full), training_bytes(saved_rows))
                for field in ('train_labels_changed_by_future_measurements',
                              'train_molecules_dropped_by_future_measurement_conflict',
                              'train_molecules_added_by_future_measurements'):
                    self.assertEqual(target['curation_audit'][field], 0, field)
                name = Path(target['csv']).stem
                ds = benchmark.load_dataset(name, target)
                if 'timeoptw_folds' in target:
                    folds = zip(benchmark.temporal_folds(ds), target['timeoptw_folds'], strict=True)
                    for (train, _), frozen in folds:
                        measured, measured_count = benchmark.historical_fit_labels(ds, train, truncated)
                        restored, restored_count = benchmark.frozen_fit_labels(ds, train, frozen)
                        np.testing.assert_array_equal(restored[train], measured[train])
                        self.assertEqual(restored_count, measured_count)
        self.assertGreater(excluded_measurements, 0)

    def test_historical_conflict_range_and_inchikey_assignment(self):
        def report(smiles, year, value, document):
            return {'canonical_smiles': smiles, 'document_year': year, 'pchembl_value': value,
                    'document_chembl_id': f'CHEMBL{document}', 'potential_duplicate': 0}

        stable = 'Cc1ccccc1'
        historical_stereo = 'C[C@H](O)CCc1ccccc1'
        future_stereo = 'C[C@@H](O)CCc1ccccc1'
        conflict = 'Oc1ccccc1'
        future = 'NCCOc1ccccc1'
        records = [report(stable, 2020, '6.0', 2), report(stable, 2020, '7.0', 1),
                   report(historical_stereo, 2020, '7.25', 3),
                   report(conflict, 2019, '5.0', 4), report(conflict, 2020, '6.01', 5),
                   report(stable, 2021, '6.2', 6), report(historical_stereo, 2022, '9.00', 7),
                   report(future_stereo, 2022, '6.0', 8), report(conflict, 2023, '5.5', 9),
                   report(future, 2024, '5.00', 10), report(future, 2025, '5.80', 11),
                   report(future, 2026, '9.00', 12)]
        rows, audit, _ = curate(records, 'CHEMBL203', 'IC50')
        self.assertEqual([(r['smiles'], r['y'], r['first_year'], r['document_chembl_id'], r['split'])
                          for r in rows],
                         [(stable, Decimal('6.5'), 2020, 'CHEMBL1', 'train'),
                          (historical_stereo, Decimal('7.25'), 2020, 'CHEMBL3', 'train'),
                          (future, Decimal('5.40'), 2024, 'CHEMBL10', 'test')])
        self.assertEqual(audit['conflict_dropped_molecules'], 1)
        self.assertEqual(audit['test_molecules_dropped_for_train_inchikey14_overlap'], 1)

    def test_moleculeace_v2_0_1_cliff_rules(self):
        cases = (
            ('whole ECFP4 match only at 1024 bits',
             'CC(=O)N1CC[C@H](N2C(=O)N(c3ccccc3Cl)Cc3cnc(Nc4ccc(N5CCN(C)CC5)c(C)c4)nc32)C1',
             'Cc1cc(Nc2ncc3c(n2)N([C@H]2CCN(C(=O)C4CC4)C2)C(=O)N(c2ccccc2Cl)C3)ccc1N1CCN(C)CC1',
             '7.01', 1, (1, 1), (0, 1)),
            ('generic full graph only', 'Cc1ccccc1', 'Oc1ccccc1', '7.01', 1, (1, 1), (0, 1)),
            ('Levenshtein exactly 0.90, test only', 'Cc1ccccc1', 'CCc1ccccc1', '7.01', 0, (1, 1), (0, 0)),
            ('same Murcko ring alone', 'CCc1ccccc1', 'NCCOc1ccccc1', '7.01', 1, (0, 0), (0, 0)),
            ('potency difference exactly 10x', 'Cc1ccccc1', 'Oc1ccccc1', '7.00', 1, (0, 0), (0, 0)),
        )
        for case, left, right, potency, n_train, cliff, prospective in cases:
            with self.subTest(case=case):
                rows = [{'smiles': left, 'y': Decimal('6.00')}, {'smiles': right, 'y': Decimal(potency)}]
                label_cliffs(rows, n_train)
                self.assertEqual(tuple(row['cliff_mol'] for row in rows), cliff)
                self.assertEqual(tuple(row['cliff_prosp'] for row in rows), prospective)

    def test_hard_thresholds_and_cliff_flags(self):
        for target, _, rows in self.datasets:
            with self.subTest(target=target['target_id']):
                train = [row for row in rows if row['split'] == 'train']
                test = [row for row in rows if row['split'] == 'test']
                self.assertTrue(all(row[flag] in ('0', '1') for row in rows for flag in ('cliff_mol', 'cliff_prosp')))
                self.assertTrue(all(row['cliff_prosp'] == '0' for row in train))
                self.assertTrue(all(int(row['cliff_mol']) >= int(row['cliff_prosp']) for row in test))
                actual = {'n_train': len(train), 'n_test': len(test),
                          'n_test_cliff': sum(int(row['cliff_mol']) for row in test),
                          'n_prosp_cliff': sum(int(row['cliff_prosp']) for row in test)}
                for field, minimum in MINIMUMS.items():
                    self.assertEqual(actual[field], target[field], field)
                    self.assertGreaterEqual(actual[field], minimum, field)
                self.assertEqual(target['test_cliff_fraction'], actual['n_test_cliff'] / len(test))
                self.assertEqual(target['prospective_cliff_fraction'], actual['n_prosp_cliff'] / len(test))
                self.assertGreaterEqual(target['test_to_train_median_s_max'], 0)
                self.assertLessEqual(target['test_to_train_median_s_max'], 1)

    def test_csv_integrity(self):
        for target, _, _ in self.datasets:
            with self.subTest(file=target['csv']):
                self.assertEqual(sha256(CACHE / target['csv']), target['csv_sha256'])

    @unittest.skipUnless(RAW_CACHE_PRESENT, 'requires the original ChEMBL response cache')
    def test_cached_source_integrity(self):
        files = dict(self.manifest['source_metadata_files'])
        for entry in self.manifest['screened']:
            for attempt in entry['endpoint_attempts']:
                files.update(attempt['raw_pages'])
        for filename, digest in files.items():
            with self.subTest(file=filename):
                self.assertEqual(sha256(CACHE / filename), digest)


class TemporalModelLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entry = benchmark.manifest_targets()[benchmark.PILOT]
        cls.ds = benchmark.load_dataset(benchmark.PILOT, cls.entry)

    def test_timeoptw_expanding_window_and_document_isolation(self):
        ds = self.ds
        blocks = benchmark.temporal_blocks(ds)
        self.assertEqual(len(blocks), 4)
        self.assertTrue(all(block.size for block in blocks))
        np.testing.assert_array_equal(np.sort(np.concatenate(blocks)), ds.train)
        folds = benchmark.temporal_folds(ds)
        self.assertEqual(len(folds), 3)
        for block, (train, validation) in enumerate(folds, 1):
            with self.subTest(fold=block):
                np.testing.assert_array_equal(train, np.concatenate(blocks[:block]))
                np.testing.assert_array_equal(validation, blocks[block])
                self.assertLessEqual(ds.year[train].max(), ds.year[validation].min())
                self.assertFalse(set(ds.document[train]) & set(ds.document[validation]))
                self.assertFalse(np.intersect1d(ds.test, np.r_[train, validation]).size)

    def test_frozen_timeoptw_labels_and_fold_alignment(self):
        if RAW_CACHE_PRESENT and 'timeoptw_folds' not in self.entry:
            self.skipTest('this cache was generated from raw responses, without a frozen fold manifest')
        for name, entry in benchmark.manifest_targets().items():
            with self.subTest(target=name):
                ds = benchmark.load_dataset(name, entry)
                for (train, _), frozen in zip(benchmark.temporal_folds(ds), entry['timeoptw_folds'], strict=True):
                    fit_y, _ = benchmark.frozen_fit_labels(ds, train, frozen)
                    np.testing.assert_array_equal(fit_y[ds.test], ds.y[ds.test])
                    self.assertEqual(np.count_nonzero(fit_y != ds.y), len(frozen['label_changes']))

    def test_full_target_predictions_bit_identical_after_test_label_permutation(self):
        ds = self.ds
        rng = np.random.default_rng(20201205)
        shuffled = ds.y.copy()
        shuffled[ds.test] = rng.permutation(shuffled[ds.test])
        self.assertGreater(np.count_nonzero(shuffled[ds.test] != ds.y[ds.test]), 0)
        np.testing.assert_array_equal(shuffled[ds.train], ds.y[ds.train])

        benchmark.configure_runtime()
        with threadpool_limits(limits=4, user_api="blas"):
            feats = benchmark.load_features(ds)
            atoms = benchmark._lfer_atom_matrix(feats)
            def predict(dataset):
                weights, _ = benchmark.calibrate(dataset, feats, atoms, "TimeOptW", (benchmark.FILM,), self.entry)
                _, kernel = benchmark._fit_kernel_bases(feats, dataset.y, dataset.train, dataset.test)
                preds, _, _ = benchmark.fit_neural(
                    feats, atoms, dataset.y, dataset.train, dataset.test, benchmark.FOLD_SEED, (benchmark.FILM,),
                )
                film = preds[benchmark.FILM]
                weight = weights[benchmark.FILM]
                return weight, (kernel, film, benchmark.mix(kernel, film, weight))

            models = (benchmark.KERNEL, benchmark.FILM, "E_Multi_FiLM_TimeOptW")
            checkpoint = benchmark.load_checkpoint(ds.name, self.entry)
            if checkpoint is None:
                reference_weight, reference = predict(ds)
                benchmark.release_memory()
            else:
                reference_weight = checkpoint["weights"]["TimeOptW"][benchmark.FILM]
                _, prediction_path = benchmark.checkpoint_paths(ds.name)
                with np.load(prediction_path) as saved:
                    np.testing.assert_array_equal(saved["y_test"], ds.y[ds.test])
                    self.assertEqual(int(saved["seeds"][0]), benchmark.FOLD_SEED)
                    reference = tuple(saved[model][0] for model in models)
            observed_weight, observed = predict(replace(ds, y=shuffled))
            benchmark.release_memory()

        self.assertEqual(reference_weight, observed_weight)
        for model, original, permuted in zip(models, reference, observed, strict=True):
            with self.subTest(model=model):
                diff = float(np.max(np.abs(original - permuted)))
                print(f"{model}: max_abs_diff={diff!r} ({ds.test.size} test predictions)", flush=True)
                self.assertEqual(diff, 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
