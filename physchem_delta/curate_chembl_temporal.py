"""Stage 1 temporal curation using ChEMBL 37 REST responses."""

import csv
import hashlib
import json
import math
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from statistics import median
from urllib.parse import parse_qs, urlsplit

import numpy as np
import rapidfuzz
import requests
from rapidfuzz.distance import Levenshtein
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold


CACHE = Path(__file__).resolve().parent / 'chembl_temporal_cache'
RAW = CACHE / 'raw'
WRAPPER = os.environ.get('CHEMBL_API_WRAPPER')
API_URL = os.environ.get('CHEMBL_API_URL', 'https://www.ebi.ac.uk/chembl/api/data').rstrip('/')
RELEASE = 'ChEMBL_37'
CUT = 2020
END_YEAR = 2025
LIMIT = 1000
N_TARGETS = 10
MINIMUMS = {'n_train': 300, 'n_test': 80, 'n_test_cliff': 15, 'n_prosp_cliff': 10}
FIELDS = ('smiles', 'inchikey14', 'y', 'first_year', 'document_chembl_id', 'split', 'cliff_mol', 'cliff_prosp')
ACE_COMMIT = '7e6de0bd2968c56589c580f2a397f01c531ede26'
ACE_SOURCE = f'https://github.com/molML/MoleculeACE/tree/{ACE_COMMIT}/MoleculeACE'
ACE_CLIFF_SOURCE = ('https://github.com/molML/MoleculeACE/blob/'
                    '8ddf6cf7ee061a37c9ceee21d126fe222c751744/MoleculeACE/benchmark/cliffs.py')
# 30 upstream datasets, with Ki and EC50 both present for CHEMBL237.
ACE_TARGETS = frozenset('''CHEMBL1862 CHEMBL1871 CHEMBL2034 CHEMBL2047 CHEMBL204
CHEMBL2147 CHEMBL214 CHEMBL218 CHEMBL219 CHEMBL228 CHEMBL231 CHEMBL233 CHEMBL234
CHEMBL235 CHEMBL236 CHEMBL237 CHEMBL238 CHEMBL239 CHEMBL244 CHEMBL262 CHEMBL264
CHEMBL2835 CHEMBL287 CHEMBL2971 CHEMBL3979 CHEMBL4005 CHEMBL4203 CHEMBL4616 CHEMBL4792'''.split())

CANDIDATES = (
    ('CHEMBL203', ('IC50', 'Ki'), 'Kinase'),
    ('CHEMBL279', ('IC50',), 'Kinase'),
    ('CHEMBL251', ('Ki',), 'GPCR'),
    ('CHEMBL253', ('Ki',), 'GPCR'),
    ('CHEMBL205', ('Ki',), 'Metalloenzyme'),
    ('CHEMBL240', ('IC50',), 'Ion channel'),
    ('CHEMBL217', ('Ki',), 'GPCR'),
    ('CHEMBL2487', ('IC50',), 'Aspartyl protease'),
    ('CHEMBL220', ('IC50',), 'Hydrolase'),
    ('CHEMBL325', ('IC50',), 'Epigenetic enzyme'),
    ('CHEMBL284', ('IC50',), 'Serine protease'),
    ('CHEMBL260', ('IC50',), 'Kinase'),
    ('CHEMBL256', ('Ki',), 'GPCR'),
    ('CHEMBL206', ('IC50',), 'Nuclear receptor'),
    ('CHEMBL225', ('Ki',), 'GPCR'),
    ('CHEMBL3105', ('IC50',), 'ADP-ribosyltransferase'),
    ('CHEMBL1824', ('IC50',), 'Kinase'),
    ('CHEMBL222', ('Ki',), 'Transporter'),
    ('CHEMBL340', ('IC50',), 'Oxidoreductase'),
    ('CHEMBL5145', ('IC50',), 'Kinase'),
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def fetch(name, endpoint, *, filters=(), ids=None, limit=None, offset=None, refresh=False):
    """Reuse a complete cached page or fetch it from ChEMBL."""
    path = RAW / f'{name}.json'
    if path.exists() and not refresh:
        data = read_json(path)
        if data.get('status') != 'error':
            return data

    pending = path.with_suffix('.partial')
    for attempt in range(3):
        try:
            if WRAPPER:
                command = ['uv', 'run', WRAPPER, endpoint, '--output', str(pending)]
                if filters:
                    command.extend(['--filter', *(f'{key}={value}' for key, value in filters)])
                for flag, value in (('--ids', ids), ('--limit', limit), ('--offset', offset)):
                    if value is not None:
                        command.extend([flag, str(value)])
                result = subprocess.run(command, capture_output=True, text=True, timeout=120)
                if result.returncode != 0:
                    raise RuntimeError(result.stderr.strip() or result.stdout.strip())
                data = read_json(pending)
            else:
                resource = f'{endpoint}/set/{ids}' if ids else endpoint
                response = requests.get(f'{API_URL}/{resource}.json',
                                        params={**dict(filters), 'limit': limit, 'offset': offset},
                                        timeout=120)
                response.raise_for_status()
                data = response.json()
                pending.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
            if data.get('status') == 'error':
                raise RuntimeError(str(data))
            pending.replace(path)
            return data
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired,
                requests.RequestException) as error:
            if attempt == 2:
                raise RuntimeError(f'{name}: {error}') from error
            time.sleep(2 ** (attempt + 1))


def activity_filters(target, endpoint):
    return (('target_chembl_id', target), ('standard_type', endpoint),
            ('assay_type', 'B'), ('standard_relation', '='))


def verify_activity_filters(records, target, endpoint):
    expected = (target, endpoint, 'B', '=')
    fields = ('target_chembl_id', 'standard_type', 'assay_type', 'standard_relation')
    if any(tuple(record.get(field) for field in fields) != expected for record in records):
        raise ValueError(f'{target} {endpoint}: ChEMBL returned records outside the filters')


def pull_activities(target, endpoint, workers):
    def page(offset):
        name = f'{target}_{endpoint}_offset_{offset}'
        data = fetch(name, 'activity', filters=activity_filters(target, endpoint),
                     limit=LIMIT, offset=offset)
        return data, f'raw/{name}.json'

    first = page(0)
    metadata = first[0]['page_meta']
    total = metadata['total_count']
    step = metadata['limit']
    if total and step <= 0:
        raise ValueError(f'{target} {endpoint}: invalid API page size {step}')
    print(f'{target} {endpoint}: {total:,} activity records', flush=True)
    records, paths = [], []
    offsets = list(range(0, total, step)) if total else [0]
    for offset, (data, path) in zip(offsets, [first, *workers.map(page, offsets[1:])], strict=True):
        metadata = data['page_meta']
        rows = data['activities']
        expected_next = offset + step if offset + step < total else None
        next_url = metadata['next']
        next_offset = int(parse_qs(urlsplit(next_url).query)['offset'][0]) if next_url else None
        if (metadata['total_count'], metadata['offset'], metadata['limit'], len(rows), next_offset) != (
                total, offset, step, min(step, total - offset), expected_next):
            raise ValueError(f'Inconsistent pagination in {path}: {metadata}, {len(rows)} records')
        records.extend(rows)
        paths.append(path)
    if len({record['activity_id'] for record in records}) != total:
        raise ValueError(f'{target} {endpoint}: duplicate activity IDs in pagination')
    verify_activity_filters(records, target, endpoint)
    return records, paths


def document_years(records, target, endpoint):
    missing = sorted({record['document_chembl_id'] for record in records
                      if type(record.get('document_year')) is not int and record.get('document_chembl_id')})
    years, paths = {}, []
    for start in range(0, len(missing), 50):
        ids = missing[start:start + 50]
        name = f'{target}_{endpoint}_documents_{start}'
        data = fetch(name, 'document', ids=';'.join(ids), limit=len(ids))
        documents = data['documents']
        if (data.get('page_meta', {}).get('next') or
                {doc['document_chembl_id'] for doc in documents} != set(ids)):
            raise ValueError(f'{name}: document batch incomplete')
        years.update((doc['document_chembl_id'], doc.get('year')) for doc in documents)
        paths.append(f'raw/{name}.json')
    return years, paths


def historical_records(records, document_paths):
    """Rebuild the input available through CUT, using any cached year backfills."""
    years = {doc['document_chembl_id']: doc.get('year')
             for path in document_paths for doc in read_json(CACHE / path)['documents']}
    for record in records:
        year = record.get('document_year')
        if type(year) is not int:
            year = years.get(record.get('document_chembl_id'))
            record = {**record, 'document_year': year}
        if type(year) is int and year <= CUT:
            yield record


FRAGMENT = rdMolStandardize.LargestFragmentChooser()
UNCHARGER = rdMolStandardize.Uncharger()


@lru_cache(maxsize=50000)
def standardize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, 'unparseable_smiles'
    try:
        mol = UNCHARGER.uncharge(FRAGMENT.choose(mol))
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        if mol.GetNumHeavyAtoms() < 6:
            return None, 'heavy_atoms_below_6'
        if Descriptors.MolWt(mol) > 1000:
            return None, 'molecular_weight_above_1000'
        key = Chem.MolToInchiKey(mol).split('-')[0]
        if not re.fullmatch(r'[A-Z]{14}', key):
            return None, 'invalid_inchikey14'
        return (Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), key), None
    except (ValueError, RuntimeError):
        return None, 'rdkit_standardization_error'


def curate(records, target, endpoint):
    stats = Counter()
    eligible = []
    for record in records:
        try:
            y = Decimal(str(record.get('pchembl_value')))
            valid_label = y.is_finite() and math.isfinite(float(y))
        except InvalidOperation:
            valid_label = False
        if not valid_label:
            stats['invalid_pchembl'] += 1
        elif not (record.get('canonical_smiles') or '').strip():
            stats['missing_smiles'] += 1
        elif (record.get('data_validity_comment') or '').strip():
            stats['data_validity_comment'] += 1
        elif record.get('potential_duplicate') != 0:
            stats['potential_duplicate_not_zero'] += 1
        elif not re.fullmatch(r'CHEMBL\d+', record.get('document_chembl_id') or ''):
            stats['missing_or_invalid_document_id'] += 1
        else:
            eligible.append((record, y))

    years, document_paths = document_years([record for record, _ in eligible], target, endpoint)
    groups = defaultdict(list)
    for record, y in eligible:
        document = record['document_chembl_id']
        year = record.get('document_year')
        if type(year) is not int:
            year = years.get(document)
            if type(year) is not int:
                stats['missing_document_year'] += 1
                continue
            stats['document_year_backfilled'] += 1
        if year > END_YEAR:
            stats['document_year_after_study_window'] += 1
            continue
        standardized, reason = standardize(record['canonical_smiles'])
        if reason:
            stats[reason] += 1
            continue
        smiles, key = standardized
        groups[smiles].append((year, document, y, key))
        stats['eligible_records_after_standardization'] += 1

    rows = []
    for smiles, reports in groups.items():
        earliest_year, earliest_document, _, key = min(reports)
        is_train = earliest_year <= CUT
        labels = [y for year, _, y, _ in reports if not is_train or year <= CUT]
        cross_cutoff = len(labels) < len(reports)
        if cross_cutoff:
            stats['canonical_groups_with_pre_and_post_cutoff_reports'] += 1
            stats['post_cutoff_measurements_excluded_from_training_aggregation'] += len(reports) - len(labels)
        if max(labels) - min(labels) > 1:
            stats['conflict_dropped_molecules'] += 1
            continue
        if cross_cutoff:
            stats['retained_train_molecules_with_post_cutoff_measurements'] += 1
        rows.append({'smiles': smiles, 'inchikey14': key, 'y': median(labels),
                     'first_year': earliest_year, 'document_chembl_id': earliest_document,
                     'split': 'train' if is_train else 'test',
                     'cliff_mol': 0, 'cliff_prosp': 0})

    historical_keys = {row['inchikey14'] for row in rows if row['split'] == 'train'}
    kept = [row for row in rows if row['split'] == 'train' or row['inchikey14'] not in historical_keys]
    stats['test_molecules_dropped_for_train_inchikey14_overlap'] = len(rows) - len(kept)
    stats['canonical_groups_before_conflict_filter'] = len(groups)
    kept.sort(key=lambda row: (row['first_year'], row['document_chembl_id'], row['smiles']))
    return kept, dict(sorted(stats.items())), document_paths


def fingerprints(mols, *, size, chiral=False):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=size, includeChirality=chiral)
    return np.asarray([generator.GetFingerprintAsNumPy(mol) for mol in mols], dtype=np.float32)


def generic_graph(mol):
    try:
        return MurckoScaffold.MakeScaffoldGeneric(mol)
    except Exception:  # MoleculeACE v2.0.1 fallback when genericization fails.
        return MurckoScaffold.GetScaffoldForMol(mol)


def tanimoto(left, right, left_sizes, right_sizes):
    intersection = left @ right.T
    union = left_sizes[:, None] + right_sizes - intersection
    # RDKit returns zero for two empty explicit bit vectors.
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union != 0)


def label_cliffs(rows, n_train):
    if not rows:
        return None
    smiles = [row['smiles'] for row in rows]
    mols = [Chem.MolFromSmiles(smile) for smile in smiles]
    whole = fingerprints(mols, size=1024)
    generic = fingerprints([generic_graph(mol) for mol in mols], size=1024)
    whole_sizes, generic_sizes = whole.sum(axis=1), generic.sum(axis=1)
    y = [row['y'] for row in rows]
    scale = 10 ** max(0, max(-label.as_tuple().exponent for label in y))
    potency = np.array([int(label * scale) for label in y], dtype=np.int64)
    lengths = np.array([len(smile) for smile in smiles])
    indices = np.arange(len(rows))
    cliff = np.zeros(len(rows), dtype=bool)
    prospective = np.zeros(len(rows), dtype=bool)

    for start in range(0, len(rows), 256):
        stop = min(start + 256, len(rows))
        block = slice(start, stop)
        eligible = ((indices[block, None] < indices[start:]) &
                    (np.abs(potency[block, None] - potency[start:]) > scale))
        whole_sim = tanimoto(whole[block], whole[start:], whole_sizes[block], whole_sizes[start:])
        generic_sim = tanimoto(generic[block], generic[start:], generic_sizes[block], generic_sizes[start:])
        matched = eligible & ((whole_sim >= 0.90) | (generic_sim >= 0.90))
        cliff[block] |= matched.any(axis=1)
        cliff[start:] |= matched.any(axis=0)
        if start < n_train:
            prospective[n_train:] |= matched[:n_train - start, n_train - start:].any(axis=0)

        max_length = np.maximum(lengths[block, None], lengths[start:])
        plausible_edit = np.abs(lengths[block, None] - lengths[start:]) <= max_length // 10
        for local_i, local_j in np.argwhere(eligible & ~matched & plausible_edit):
            i, j = int(local_i + start), int(local_j + start)
            cross_cutoff = i < n_train <= j
            if cliff[i] and cliff[j] and (not cross_cutoff or prospective[j]):
                continue
            cutoff = int(max_length[local_i, local_j] // 10)
            if Levenshtein.distance(smiles[i], smiles[j], score_cutoff=cutoff) <= cutoff:
                cliff[i] = cliff[j] = True
                if cross_cutoff:
                    prospective[j] = True

    for row, is_cliff, is_prospective in zip(rows, cliff, prospective, strict=True):
        row['cliff_mol'] = int(is_cliff)
        row['cliff_prosp'] = int(is_prospective)

    if not 0 < n_train < len(rows):
        return None
    chiral = fingerprints(mols, size=2048, chiral=True)
    sizes = chiral.sum(axis=1)
    test_max = []
    for start in range(n_train, len(rows), 256):
        block = slice(start, start + 256)
        similarity = tanimoto(chiral[block], chiral[:n_train], sizes[block], sizes[:n_train])
        test_max.extend(similarity.max(axis=1))
    return float(np.median(np.asarray(test_max, dtype=np.float64)))


def write_csv(rows, target, endpoint):
    destination = CACHE / f'{target}_{endpoint}.csv'
    pending = destination.with_suffix('.partial')
    with pending.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(destination)
    return destination


def evaluate(target, endpoint, workers):
    records, raw_paths = pull_activities(target, endpoint, workers)
    rows, audit, document_paths = curate(records, target, endpoint)
    train = {row['smiles']: row for row in rows if row['split'] == 'train'}
    historical, _, _ = curate(historical_records(records, document_paths), target, endpoint)
    historical_train = {row['smiles']: row for row in historical}
    shared_smiles = train.keys() & historical_train.keys()
    audit.update({
        'train_labels_changed_by_future_measurements': sum(
            str(train[smiles]['y']) != str(historical_train[smiles]['y']) for smiles in shared_smiles),
        'train_molecules_dropped_by_future_measurement_conflict': len(historical_train.keys() - train.keys()),
        'train_molecules_added_by_future_measurements': len(train.keys() - historical_train.keys()),
    })
    if train != historical_train or any(audit[field] for field in (
            'train_labels_changed_by_future_measurements',
            'train_molecules_dropped_by_future_measurement_conflict',
            'train_molecules_added_by_future_measurements')):
        raise ValueError(f'{target} {endpoint}: post-cutoff measurements changed training rows')
    n_train = len(train)
    print(f'{target} {endpoint}: {n_train:,} train, {len(rows) - n_train:,} test after curation', flush=True)
    s_max = label_cliffs(rows, n_train)
    test = rows[n_train:]
    summary = {
        'endpoint': endpoint,
        'n_raw_activity_records': len(records),
        'n_train': n_train,
        'n_test': len(test),
        'n_test_cliff': sum(row['cliff_mol'] for row in test),
        'n_prosp_cliff': sum(row['cliff_prosp'] for row in test),
        'train_year_range': [rows[0]['first_year'], rows[n_train - 1]['first_year']] if n_train else None,
        'test_year_range': [test[0]['first_year'], test[-1]['first_year']] if test else None,
        'test_to_train_median_s_max': s_max,
        'curation_audit': audit,
        'raw_pages': {path: sha256(CACHE / path) for path in raw_paths + document_paths},
    }
    summary['test_cliff_fraction'] = summary['n_test_cliff'] / len(test) if test else None
    summary['prospective_cliff_fraction'] = summary['n_prosp_cliff'] / len(test) if test else None
    summary['rejection_reasons'] = [f'{field}={summary[field]} < {minimum}'
                                    for field, minimum in MINIMUMS.items() if summary[field] < minimum]
    print(f'{target} {endpoint}: test cliffs={summary["n_test_cliff"]}, '
          f'prospective cliffs={summary["n_prosp_cliff"]}, '
          f'{summary["rejection_reasons"] or "passes all thresholds"}', flush=True)
    return rows, summary


def write_manifest(manifest):
    path = CACHE / 'manifest.json'
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pending.replace(path)


def release_status(name, *, refresh=False):
    status = fetch(name, 'status', refresh=refresh)
    if status.get('chembl_db_version') != RELEASE:
        raise RuntimeError(f'Expected {RELEASE} in {name}, got {status.get("chembl_db_version")}')
    return status


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog('rdApp.warning')
    status = release_status('status')
    probe = fetch('filter_probe_CHEMBL203_IC50', 'activity',
                  filters=activity_filters('CHEMBL203', 'IC50'), limit=5, offset=0)
    if len(probe['activities']) != 5 or probe['page_meta']['limit'] != 5:
        raise ValueError('The five-row filter probe did not return five activities')
    verify_activity_filters(probe['activities'], 'CHEMBL203', 'IC50')
    print('Filter probe: 5/5 exact IC50 binding records', flush=True)

    candidate_ids = ','.join(target for target, _, _ in CANDIDATES)
    metadata = fetch('target_metadata_offset_0', 'target',
                     filters=(('target_chembl_id__in', candidate_ids),),
                     limit=len(CANDIDATES), offset=0)
    targets = {row['target_chembl_id']: row for row in metadata['targets']}
    if metadata['page_meta']['next'] or set(targets) != set(candidate_ids.split(',')):
        raise ValueError('Candidate target metadata is incomplete')

    manifest = {
        'complete': False,
        'chembl_release': status['chembl_db_version'],
        'chembl_release_date': status['chembl_release_date'],
        'chembl_api': 'custom wrapper' if WRAPPER else API_URL,
        **({'chembl_api_wrapper_sha256': sha256(Path(WRAPPER))} if WRAPPER else {}),
        'chembl_license': 'https://www.ebi.ac.uk/chembl/',
        'source_metadata_files': {
            f'raw/{name}.json': sha256(RAW / f'{name}.json')
            for name in ('status', 'filter_probe_CHEMBL203_IC50', 'target_metadata_offset_0')},
        'versions': {'rdkit': rdBase.rdkitVersion, 'numpy': np.__version__, 'rapidfuzz': rapidfuzz.__version__},
        't_cut': CUT,
        'last_document_year': END_YEAR,
        'n_required_targets': N_TARGETS,
        'minimums': MINIMUMS,
        'moleculeace': {'source': ACE_SOURCE, 'n_datasets': 30, 'n_unique_targets': len(ACE_TARGETS),
                        'excluded_targets': sorted(ACE_TARGETS), 'cliff_version': 'v2.0.1',
                        'cliff_source': ACE_CLIFF_SOURCE},
        'curation': {
            'measurement_filters': 'B exact (=), finite pChEMBL, valid SMILES and integer document year, '
                                   'empty data_validity_comment, potential_duplicate=0',
            'standardization': 'LargestFragmentChooser, Uncharger, canonical isomeric SMILES, '
                               'InChIKey first block, >=6 heavy atoms, MolWt <=1000',
            'document': 'Earliest eligible measurement year. Ties use the lexicographically first document ID.',
            'label': 'Median pChEMBL (larger is stronger) over in-scope measurements. Drop range >1.0.',
            'temporal_label_scope': 'Train uses measurements through 2020 for both median and conflict range. '
                                    'Test uses 2021–2025 for molecules first reported in that window.',
            'training_invariance_audit': 'Compare pre-cliff training rows from the full raw cache and from '
                                         'records truncated at the cutoff after document-year backfills.',
            'overlap_policy': 'Keep train rows and remove any test rows with train inchikey14.',
            'cliff': 'MoleculeACE v2.0.1: absolute pChEMBL delta >1.0 and at least one similarity >=0.90. '
                     'Use Tanimoto on either whole-molecule or full-molecule generic graph ECFP4 '
                     '(achiral radius 2, 1024 bits), or normalized Levenshtein on canonical isomeric SMILES. '
                     'Fall back to the regular Murcko scaffold if full-graph genericization fails.',
            'cliff_mol': 'Membership in any qualifying pair after curation, across both splits.',
            'cliff_prosp': 'Test membership in a qualifying test-train pair. All train flags are zero.',
            's_max': 'Median over test molecules of their maximum chiral 2048-bit ECFP4 Tanimoto to train.',
        },
        'candidate_order': [{'target_id': target, 'endpoints': list(endpoints), 'protein_family': family}
                            for target, endpoints, family in CANDIDATES],
        'screened': [],
        'selected': [],
        'not_screened_after_selection': [],
    }

    fetching_candidates = False
    with ThreadPoolExecutor(max_workers=4) as workers:
        for rank, (target, endpoints, family) in enumerate(CANDIDATES, 1):
            if len(manifest['selected']) == N_TARGETS:
                manifest['not_screened_after_selection'].append(target)
                continue
            info = targets[target]
            entry = {'rank': rank, 'target_id': target, 'protein_family': family,
                     'target_name': info['pref_name'], 'target_type': info['target_type'],
                     'organism': info['organism'], 'status': 'rejected', 'rejection_reasons': [],
                     'endpoint_attempts': []}
            if target in ACE_TARGETS:
                entry['rejection_reasons'].append('MoleculeACE target ID overlap')
            if (info['organism'], info['target_type']) != ('Homo sapiens', 'SINGLE PROTEIN'):
                entry['rejection_reasons'].append('ChEMBL target is not a human single protein')
            if target == 'CHEMBL2487' and info['pref_name'] != 'Beta-secretase 1':
                entry['rejection_reasons'].append(f'ChEMBL 37 maps the listed ID to {info["pref_name"]}, '
                                                  'which conflicts with the handoff identity BACE1')
            if not entry['rejection_reasons']:
                for endpoint in endpoints:
                    if not fetching_candidates and not (RAW / f'{target}_{endpoint}_offset_0.json').exists():
                        release_status('status_before_new_candidates', refresh=True)
                        name = 'raw/status_before_new_candidates.json'
                        manifest['source_metadata_files'][name] = sha256(CACHE / name)
                        fetching_candidates = True
                    rows, summary = evaluate(target, endpoint, workers)
                    entry['endpoint_attempts'].append(summary)
                    if not summary['rejection_reasons']:
                        output = write_csv(rows, target, endpoint)
                        entry['status'] = 'selected'
                        manifest['selected'].append({
                            'rank': rank, 'target_id': target, 'target_name': info['pref_name'],
                            'protein_family': family, 'csv': output.name, 'csv_sha256': sha256(output),
                            **summary,
                        })
                        break
                if entry['status'] == 'rejected':
                    entry['rejection_reasons'] = [f'{attempt["endpoint"]}: {reason}'
                                                  for attempt in entry['endpoint_attempts']
                                                  for reason in attempt['rejection_reasons']]
            if entry['status'] == 'rejected':
                print(f'{target} rejected: {"; ".join(entry["rejection_reasons"])}', flush=True)
            manifest['screened'].append(entry)
            write_manifest(manifest)

    status_name = 'status_after_new_candidates' if fetching_candidates else 'status_after'
    release_status(status_name, refresh=fetching_candidates)
    path = f'raw/{status_name}.json'
    manifest['source_metadata_files'][path] = sha256(CACHE / path)
    manifest['complete'] = len(manifest['selected']) == N_TARGETS
    write_manifest(manifest)
    print(f'{len(manifest["selected"])}/{N_TARGETS} targets selected. Manifest: {CACHE / "manifest.json"}', flush=True)
    if not manifest['complete']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
