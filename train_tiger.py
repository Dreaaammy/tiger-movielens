"""Обучить обе части TIGER на каталоге и обучающих историях"""
import argparse
import json
from pathlib import Path
from time import perf_counter

from run import load_data
from submission import TIGER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('checkpoints/tiger.pt'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    catalog, histories, _ = load_data(args.data_dir, ())
    start = perf_counter()
    model = TIGER(args.seed).fit(catalog, histories, epochs=args.epochs)
    elapsed = perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(json.dumps(dict(seed=args.seed, epochs=args.epochs, fit_s=elapsed,
                          prefixes=sum(max(0, len(h) - 1) for h in histories),
                          token_cross_entropy=model.losses), indent=2))


if __name__ == '__main__':
    main()
