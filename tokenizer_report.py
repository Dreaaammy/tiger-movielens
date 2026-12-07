"""Обучить токенизатор на каталоге и вывести диагностику в JSON"""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from tokenizer import train_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=Path('data/catalog.json'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--entries', type=int, required=True)
    parser.add_argument('--weights', type=Path, help='сохранить веса обученного RQ-VAE')
    args = parser.parse_args()
    catalog = {int(i): v for i, v in json.loads(args.catalog.read_bytes()).items()}
    if not catalog or args.epochs < 1 or args.entries < 1:
        parser.error('нужны непустой каталог, положительные epochs и entries')
    start = perf_counter()
    tokenizer, semantic_ids = train_tokenizer(catalog, args.seed, args.epochs, args.entries)
    fit_s = perf_counter() - start

    items = sorted(catalog)
    features = torch.tensor([catalog[item] for item in items], dtype=torch.float32)
    with torch.inference_mode():
        restored, codes, _ = tokenizer(features)
    base = [tuple(row) for row in codes.tolist()]
    counts = Counter(base)
    shared = sum(n for n in counts.values() if n > 1)
    assert all(semantic_ids[i][:-1] == code for i, code in zip(items, base))
    unique_full_codes = len(set(semantic_ids.values()))
    assert unique_full_codes == len(items)
    if args.weights:
        args.weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tokenizer.state_dict(), args.weights)
    print(json.dumps({
        'seed': args.seed, 'epochs': args.epochs, 'fit_s': fit_s, 'items': len(items),
        'book_sizes': [len(book) for book in tokenizer.codebooks],
        'used_per_level': [len(set(column)) for column in zip(*base)],
        'distinct_base_codes': len(counts), 'items_with_shared_base': shared,
        'collision_fraction': shared / len(items), 'unique_full_codes': unique_full_codes,
        'reconstruction_mse': F.mse_loss(restored, features).item(),
        'mean_feature_mse': (features - features.mean(dim=0)).square().mean().item(),
    }, indent=2))


if __name__ == '__main__':
    main()
