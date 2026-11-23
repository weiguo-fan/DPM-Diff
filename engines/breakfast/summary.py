"""CPU-only summary of saved fivefold evaluations; never trains or runs inference."""
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
KEYS = ['F1@10', 'F1@25', 'F1@50', 'Edit', 'Acc', 'Avg']
# Derive the protocol from this project's frozen configs instead of a copied dataset constant.
CONFIGS = {int(p.stem[1:]): json.loads(p.read_text()) for p in sorted((ROOT / 'configs').glob('S*.json'))}
if not CONFIGS:
    raise ValueError('No fold configs found; install summary into an experiment project')
FOLDS = set(CONFIGS)
DATASETS = {c['dataset_name'].lower() for c in CONFIGS.values()}
FINALS = {int(c['num_epochs']) - 1 for c in CONFIGS.values()}
FREQUENCIES = {int(c['log_freq']) for c in CONFIGS.values()}
if len(DATASETS) != 1 or len(FINALS) != 1 or len(FREQUENCIES) != 1:
    raise ValueError('Inconsistent fold protocols')
DATASET = next(iter(DATASETS))
FINAL = next(iter(FINALS))
FREQUENCY = next(iter(FREQUENCIES))
EXPECTED = {'gtea': (4, 10000, 7, 11), '50salads': (5, 5000, 10, 19), 'breakfast': (4, 1000, {1:252,2:451,3:433,4:576}, 48)}
if DATASET not in EXPECTED:
    raise ValueError('Unsupported dataset: ' + DATASET)
NFOLD, EXPECTED_FINAL, TEST_VIDEOS, NUM_CLASSES = EXPECTED[DATASET]
PROFILES = {c.get('summary_profile', 'default') for c in CONFIGS.values()}
if len(PROFILES) != 1:
    raise ValueError('Inconsistent summary profile')
PROFILE = next(iter(PROFILES))
if PROFILE == 'actfusion_official_50salads':
    if DATASET != '50salads': raise ValueError('ActFusion official profile requires 50Salads')
    EXPECTED_FINAL = 7000
elif PROFILE == 'actfusion_gtea':
    if DATASET != 'gtea': raise ValueError('ActFusion GTEA profile requires GTEA')
elif PROFILE != 'default':
    raise ValueError('Unknown explicit summary profile: ' + PROFILE)

if FOLDS != set(range(1, NFOLD+1)) or FINAL != EXPECTED_FINAL or FREQUENCY != (20 if DATASET=='breakfast' else 100):
    raise ValueError('Fold count or evaluation schedule does not match the selected dataset')
EPOCHS = set(range(0, FINAL+1, FREQUENCY))
FIXED = [580, 1000] if DATASET=='breakfast' else ([5000, 7000] if PROFILE == 'actfusion_official_50salads' else ([5000, 10000] if DATASET == 'gtea' else [3300, 3400, 5000]))



def native(value):
    if isinstance(value, np.generic):
        return native(value.item())
    if isinstance(value, np.ndarray):
        return native(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {native(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Non-finite summary value')
    return value


def atomic_json(path, value):
    text = json.dumps(native(value), indent=2, allow_nan=False)
    json.loads(text)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def metric(path):
    raw = np.load(path, allow_pickle=True).item()
    row = {key: float(raw[key]) for key in KEYS[:-1]}
    if not all(math.isfinite(value) and 0 <= value <= 100 for value in row.values()):
        raise ValueError(f'Invalid saved metrics: {path}')
    row['Avg'] = sum(row.values()) / 5
    return row


def load_grid(root):
    rows, sources = {}, {}
    for path in sorted((root / 'results').glob('*/test_results_decoder-agg_epoch*.npy')):
        fold_match = re.search(r'-S(\d+)$', path.parent.name)
        epoch_match = re.fullmatch(r'test_results_decoder-agg_epoch(\d+)\.npy', path.name)
        if not fold_match or not epoch_match:
            continue
        fold, epoch = int(fold_match[1]), int(epoch_match[1])
        if fold in rows.setdefault(epoch, {}):
            raise ValueError(f'Duplicate fold/epoch: {fold}, {epoch}')
        rows[epoch][fold] = metric(path)
        sources[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return rows, sources


def validate_metric_grid(rows):
    if set(rows) != EPOCHS or any(set(folds) != FOLDS for folds in rows.values()):
        raise ValueError(f'Expected {NFOLD} folds at all {len(EPOCHS)} evaluation epochs')
    for folds in rows.values():
        for row in folds.values():
            if not math.isclose(row['Avg'], sum(row[k] for k in KEYS[:-1]) / 5, abs_tol=1e-10):
                raise ValueError('Avg definition mismatch')


def aggregate(rows):
    rows = list(rows)
    return {key: {'mean': float(np.mean([r[key] for r in rows])),
                  'std': float(np.std([r[key] for r in rows], ddof=0))} for key in KEYS}


def common_best(rows):
    return max(rows, key=lambda epoch: (aggregate(rows[epoch].values())['Avg']['mean'],
                                       aggregate(rows[epoch].values())['F1@50']['mean'], -epoch))


def paired(rows, reference, epoch):
    baseline = reference.get(epoch, {})
    if set(baseline) != FOLDS:
        return {'status': 'reference unavailable or incomplete', 'available_folds': sorted(baseline)}
    delta = {s: {k: rows[epoch][s][k] - baseline[s][k] for k in KEYS} for s in sorted(FOLDS)}
    return {'status': 'complete', 'reference_metrics': aggregate(baseline.values()),
            'per_fold': delta, 'metrics': aggregate(delta.values()),
            'improved_folds': {k: sum(v[k] > 0 for v in delta.values()) for k in KEYS}}


def main():
    rows, hashes = load_grid(ROOT)
    validate_metric_grid(rows)
    for split in sorted(FOLDS):
        cfg = json.loads((ROOT / f'configs/S{split}.json').read_text())
        out = ROOT / 'results' / cfg['naming']
        if not (out / f'epoch-{FINAL}.model').is_file() or not (out / 'latest.pt').is_file():
            raise ValueError(f'Missing final training products: S{split}')
        for epoch in sorted(EPOCHS):
            if len(list((out / f'predictions/epoch-{epoch}/prediction').glob('*.txt'))) != (TEST_VIDEOS[split] if isinstance(TEST_VIDEOS,dict) else TEST_VIDEOS):
                raise ValueError(f'Incomplete predictions: S{split}, epoch {epoch}')
    best = common_best(rows)
    independent = {s: max(rows, key=lambda e: (rows[e][s]['Avg'], rows[e][s]['F1@50'], -e))
                   for s in sorted(FOLDS)}
    result = {'selection': f'{NFOLD}-fold common epoch: mean Avg, then mean F1@50, then earlier epoch',
              'std_ddof': 0, 'metric_source': 'saved final decoder-agg evaluations; no inference',
              'common_best_epoch': best, 'common_best': aggregate(rows[best].values()),
              'common_best_per_fold': rows[best],
              'fixed': {e: aggregate(rows[e].values()) for e in FIXED},
              'all_folds': rows, 'evaluation_source_sha256': hashes,
              'independent_best_supplement': {'primary_result': False, 'epochs': independent,
                  'per_fold': {s: rows[e][s] for s, e in independent.items()},
                  'metrics': aggregate(rows[e][s] for s, e in independent.items())},
              'historical_baseline_reference_only': True}
    result['summary_profile'] = PROFILE
    if PROFILE == 'actfusion_official_50salads':
        restricted = {e: f for e, f in rows.items() if e <= 5000}
        restricted_best = common_best(restricted)
        result['within_5000_common_best'] = {'epoch': restricted_best, 'metrics': aggregate(rows[restricted_best].values()), 'per_fold': rows[restricted_best], 'interpretation': 'supplement; primary result uses official 7000-epoch budget'}
    encoder_paths = [ROOT / 'results' / json.loads((ROOT / f'configs/S{split}.json').read_text())['naming'] / f'test_results_encoder_epoch{best}.npy' for split in sorted(FOLDS)]
    if all(path.is_file() for path in encoder_paths):
        result['encoder_at_decoder_common_best'] = aggregate(metric(path) for path in encoder_paths)
    else:
        result['encoder_at_decoder_common_best'] = {'status': 'not recorded by original training protocol; no additional inference performed'}
    source_path = ROOT / 'provenance/source.json'
    source = {}
    try:
        if source_path.exists(): source = json.loads(source_path.read_text())
    except (ValueError, OSError) as exc:
        result['source_metadata_warning'] = str(exc)
    comparison_roots = source.get('comparison_roots', {})
    if not isinstance(comparison_roots, dict): comparison_roots = {}
    historical_root = source.get('baseline_root', source.get('source'))
    if isinstance(historical_root, str) and historical_root and not comparison_roots:
        comparison_roots['historical_source'] = historical_root
    result['paired_fixed'], result['reference_status'] = {}, {}
    for label, root_text in comparison_roots.items():
        try:
            if not isinstance(root_text, str) or not root_text:
                raise ValueError('Reference path is not a nonempty string')
            root = Path(root_text)
            reference, reference_hashes = load_grid(root)
            valid = {e: f for e, f in reference.items() if e in EPOCHS and set(f) == FOLDS}
            result['reference_status'][label] = {'root': str(root), 'available': root.is_dir(),
                    'complete_common_epochs': len(valid), 'evaluation_source_sha256': reference_hashes}
            if set(valid) == EPOCHS:
                epoch = common_best(valid)
                result['reference_status'][label]['own_common_best'] = {'epoch': epoch, 'metrics': aggregate(valid[epoch].values())}
            result['paired_fixed'][label] = {e: paired(rows, reference, e) for e in FIXED}
            result['paired_fixed'][label]['at_current_common_best'] = {'epoch': best, **paired(rows, reference, best)}
        except Exception as exc:
            result['reference_status'][label] = {'status': 'optional reference unavailable', 'reason': repr(exc)}
    result['efficiency'] = {'status': 'not measured by this CPU-only summary; no FPS inferred',
                           'fps_denominator': 'original GT time positions'}
    try:
        from prediction_analysis import analyze
        result['prediction_analysis'] = {e: analyze(ROOT, e) for e in sorted({best, *FIXED})}
    except Exception as exc:
        result['prediction_analysis'] = {'status': 'optional diagnostic unavailable', 'reason': repr(exc)}
    atomic_json(ROOT / 'results/formal_summary.json', result)
    import csv, io
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['selection', 'epoch', 'fold', *KEYS])
    for label, epoch in [('common_best', best), *[(f'fixed_{e}', e) for e in FIXED]]:
        for split in sorted(FOLDS):
            writer.writerow([label, epoch, split, *[rows[epoch][split][key] for key in KEYS]])
        stats = aggregate(rows[epoch].values())
        writer.writerow([label, epoch, 'mean', *[stats[key]['mean'] for key in KEYS]])
        writer.writerow([label, epoch, 'std_ddof0', *[stats[key]['std'] for key in KEYS]])
    csv_path = ROOT / 'results/formal_summary.csv'
    temporary = csv_path.with_suffix('.csv.tmp')
    temporary.write_text(stream.getvalue(), encoding='utf-8')
    os.replace(temporary, csv_path)
    print(json.dumps({'common_best_epoch': best, 'common_best': result['common_best'],
                      'reference_labels': list(result['reference_status']),
                      'output': str(ROOT / 'results/formal_summary.json')}, allow_nan=False))


def check_contract():
    for split, cfg in CONFIGS.items():
        data = Path(cfg['root_data_dir']) / cfg['dataset_name']
        tests = (data / f'splits/test.split{split}.bundle').read_text().split()
        classes = (data / 'mapping.txt').read_text().splitlines()
        if len(tests) != (TEST_VIDEOS[split] if isinstance(TEST_VIDEOS,dict) else TEST_VIDEOS) or len(classes) != NUM_CLASSES:
            raise ValueError(f'Data identity mismatch: S{split}')
    sample = {k: np.float64(50.0) for k in KEYS}
    grid = {0: {s: dict(sample) for s in FOLDS}, FREQUENCY: {s: dict(sample) for s in FOLDS}}
    assert common_best(grid) == 0
    assert all(x['std'] == 0 for x in aggregate(grid[0].values()).values())
    assert json.loads(json.dumps(native({'count': np.int64(1), 'value': np.float32(.5)}))) == {'count': 1, 'value': .5}
    print(json.dumps({'contract_passed': True, 'dataset': DATASET, 'folds': NFOLD, 'evaluation_points': len(EPOCHS), 'test_videos': TEST_VIDEOS, 'classes': NUM_CLASSES, 'fixed_epochs': FIXED}))


if __name__ == '__main__':
    import sys
    if '--check-contract' in sys.argv:
        check_contract()
    else:
        main()
