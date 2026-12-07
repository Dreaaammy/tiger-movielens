"""Evaluate a fitted or checkpoint-backed recommender on validation by default"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Protocol, Self

Catalog = dict[int, list[float]]
Examples = list[tuple[list[int], int]]


class Recommender(Protocol):
    def recommend(self, history: list[int], k: int) -> list[int]: ...


class Popularity:
    """Count train interactions, including repeats; break ties by numeric ID"""
    def fit(self, catalog: Catalog, histories: list[list[int]], epochs: int = 1) -> Self:
        counts = Counter(item for history in histories for item in history)
        self.ranked = sorted(catalog, key=lambda item: (-counts[item], item))
        return self

    def recommend(self, history: list[int], k: int) -> list[int]:
        return self.ranked[:k]


def load_data(directory: Path, splits: tuple[str, ...]) -> tuple[Catalog, list[list[int]], dict[str, Examples]]:
    def read(name: str):
        with (directory / f'{name}.json').open(encoding='utf-8') as stream:
            return json.load(stream)

    catalog = {int(item): features for item, features in read('catalog').items()}
    histories = list(read('train').values())

    def split(name: str) -> Examples:
        return [(history, target) for history, target in read(name)]

    return catalog, histories, {name: split(name) for name in splits}


def evaluate(model: Recommender, examples: Examples, catalog: Catalog | None = None) -> dict[str, float]:
    hits_by_rank = Counter()
    for query, (history, target) in enumerate(examples, start=1):
        ranked = model.recommend(history, k=10)
        if (not isinstance(ranked, list) or len(ranked) > 10
                or any(type(item) is not int for item in ranked)
                or len(set(ranked)) != len(ranked)):
            raise ValueError(f'query {query}: recommend must return a list of up to 10 distinct integer IDs')
        if catalog is not None and (len(ranked) != min(10, len(catalog))
                                    or any(item not in catalog for item in ranked)):
            raise ValueError(f'query {query}: recommend must return min(10, catalog size) catalog IDs')
        if target in ranked:
            hits_by_rank[1 + ranked.index(target)] += 1
    count = len(examples) or 1  # Empty splits report zeros
    scores = {}
    for k in (5, 10):
        ranks = range(1, k + 1)
        scores[f'Recall@{k}'] = sum(hits_by_rank[r] for r in ranks) / count
        scores[f'NDCG@{k}'] = math.fsum(hits_by_rank[r] / math.log2(r + 1) for r in ranks) / count
    return scores


def build_model(args, catalog: Catalog, histories: list[list[int]]) -> Recommender:
    if args.model == 'baseline':
        return Popularity().fit(catalog, histories)
    if args.model == 'bert4rec':
        from seq_baselines import load_baseline
        return load_baseline(args.model, args.checkpoint_dir, catalog)

    from submission import TIGER
    if args.tiger_weights:
        model = TIGER.load(args.tiger_weights)
        if model.semantic_ids.keys() != catalog.keys():
            raise ValueError('TIGER checkpoint and catalog have different item IDs')
    else:
        model = TIGER(seed=args.seed).fit(catalog, histories, epochs=args.epochs)
    if args.transformer_only:
        model.context = None
    if args.beam_size is not None:
        model.beam_size = args.beam_size
    if args.transition_strength is not None:
        model.transition_strength = args.transition_strength
    return model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument('--model', choices=('baseline', 'tiger', 'bert4rec'), default='baseline')
    parser.add_argument('--data-dir', type=Path, default=root / 'data')
    parser.add_argument('--checkpoint-dir', type=Path, default=root / 'checkpoints')
    parser.add_argument('--epochs', type=int, default=6, help='TIGER training epochs (validation choice: 6)')
    parser.add_argument('--split', choices=('val', 'test', 'both'), default='val')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tiger-weights', type=Path, help='evaluate a saved TIGER without training')
    parser.add_argument('--beam-size', type=int, help='TIGER beam width (at least k when recommending)')
    parser.add_argument('--transformer-only', action='store_true', help='ablation without both context features')
    parser.add_argument('--transition-strength', type=float, help='scale of the learned transition feature')
    parser.add_argument('--timings', type=Path, help='save fit/load and evaluation times in seconds')
    args = parser.parse_args()
    tiger_options = (args.tiger_weights, args.beam_size, args.transition_strength)
    if args.model != 'tiger' and (args.transformer_only or any(v is not None for v in tiger_options)):
        parser.error('checkpoint, beam and transition options apply to TIGER')
    if args.beam_size is not None and args.beam_size < 1:
        parser.error('--beam-size must be positive')
    if args.transformer_only and args.transition_strength is not None:
        parser.error('--transformer-only and --transition-strength cannot be combined')
    if args.transition_strength is not None and not 0 <= args.transition_strength < math.inf:
        parser.error('--transition-strength must be finite and nonnegative')
    if args.model == 'tiger' and args.tiger_weights is None and args.epochs < 1:
        parser.error('--epochs must be positive')
    return args


def main() -> None:
    args = parse_args()
    splits = ('val', 'test') if args.split == 'both' else (args.split,)
    catalog, histories, queries = load_data(args.data_dir, splits)
    try:
        start = perf_counter()
        model = build_model(args, catalog, histories)
        loaded = args.model == 'bert4rec' or args.tiger_weights is not None
        timings = {'load_s' if loaded else 'fit_s': perf_counter() - start}
        scores = {}
        for name, examples in queries.items():
            start = perf_counter()
            scores[name] = evaluate(model, examples, catalog)
            timings[name + '_s'] = perf_counter() - start
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.timings:
        args.timings.write_text(json.dumps(timings, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
