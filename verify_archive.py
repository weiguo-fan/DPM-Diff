"""Verify model configurations and downloaded checkpoints without CUDA."""
import argparse
import json
import subprocess
import sys

from entrypoints import FOLDS, ROOT, configuration, pretrained, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-only', action='store_true', help='Check the index and configurations without reading weights')
    parser.add_argument('--dataset', choices=FOLDS)
    parser.add_argument('--seed', type=int, choices=range(41, 46))
    parser.add_argument('--split', type=int)
    args = parser.parse_args()
    if args.split is not None and args.dataset is None:
        parser.error('--split requires --dataset')
    if args.split is not None and not 1 <= args.split <= FOLDS[args.dataset]:
        parser.error(f'{args.dataset} expects split 1 to {FOLDS[args.dataset]}')
    try:
        records = read(ROOT / 'trained_models/index.json')['models']
        expected = {(d, s, f) for d, n in FOLDS.items() for s in range(41, 46) for f in range(1, n + 1)}
        identities = [(r['dataset'], r['seed'], r['split']) for r in records]
        if len(identities) != len(set(identities)) or set(identities) != expected:
            raise ValueError('Model index must contain exactly 65 unique dataset/seed/split entries')
        selected = [r for r in records if (args.dataset is None or r['dataset'] == args.dataset)
                    and (args.seed is None or r['seed'] == args.seed)
                    and (args.split is None or r['split'] == args.split)]
        for r in selected:
            dataset, seed, split = r['dataset'], r['seed'], r['split']
            c = configuration(dataset, seed, split)
            if c['diffusion_params']['sampling_timesteps'] != 25:
                raise ValueError(f'{dataset} seed{seed} S{split}: expected DDIM25')
            if r['config'] != f'configs/seed{seed}/{dataset}/S{split}.json':
                raise ValueError('Model index configuration path mismatch')
            if r['path'] != f'trained_models/seed{seed}/{dataset}/S{split}.model':
                raise ValueError('Model index checkpoint path mismatch')
            if r['status'] != 'available' or len(r['sha256']) != 64 or int(r['sha256'], 16) < 0 or r['size'] <= 0:
                raise ValueError('Invalid checkpoint metadata')
            if not args.metadata_only and pretrained(dataset, seed, split).stat().st_size != r['size']:
                raise ValueError('Checkpoint size mismatch')
        for seed in range(41, 46):
            for dataset in FOLDS:
                if len({r['epoch'] for r in records if r['dataset'] == dataset and r['seed'] == seed}) != 1:
                    raise ValueError(f'{dataset} seed{seed}: inconsistent common checkpoint epoch')
        paths = list(ROOT.glob('*.py'))
        paths += [p for folder in ('engines', 'dpm_diff', 'third_party', 'kernels') for p in (ROOT / folder).rglob('*.py')]
        for path in paths:
            compile(path.read_bytes(), str(path), 'exec')
        for script in ('train.py', 'evaluate.py', 'summarize.py'):
            subprocess.run([sys.executable, str(ROOT / script), '--help'], check=True, stdout=subprocess.DEVNULL)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({'models': len(selected), 'mode': 'metadata' if args.metadata_only else 'checkpoints'}))


if __name__ == '__main__':
    main()
