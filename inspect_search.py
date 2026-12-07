"""Показать прогноз для одного запроса или сверить луч с полным перебором"""
import argparse
import json
from pathlib import Path

import torch

from run import load_data
from seq_baselines import load_baseline
from submission import TIGER


def rank(items, target):
    return items.index(target) + 1 if target in items else None


@torch.inference_mode()
def exact_order(model, history):
    """Посчитать совместную вероятность каждого полного кода без отсечения"""
    codes = sorted(model.item_by_id)
    if not codes:
        return []
    step = model.token_scorer(history)
    scores = torch.zeros(len(codes), dtype=torch.float64)
    for pos in range(len(codes[0])):
        prefixes = sorted({code[:pos] for code in codes})
        row = {prefix: i for i, prefix in enumerate(prefixes)}
        log_probs = step(prefixes).log_softmax(dim=1)
        scores += log_probs[[row[c[:pos]] for c in codes], [c[pos] for c in codes]]
    order = scores.argsort(descending=True, stable=True).tolist()
    return [model.item_by_id[codes[i]] for i in order]


def inspect_query(model, bert, history, target):
    beam, trace = model.recommend_with_trace(history, 10)
    bert_order = bert.recommend(history, len(model.semantic_ids))
    bert_items = bert_order[:10]
    code = model.semantic_ids[target]
    return dict(last_items=history[-5:], target=target, code=code,
                tiger_rank=rank(beam, target), bert4rec_rank=rank(bert_items, target),
                prefix_ranks=[rank(layer, code[:d]) for d, layer in enumerate(trace, 1)],
                exact_rank=rank(exact_order(model, history), target),
                bert4rec_exact_rank=rank(bert_order, target),
                tiger_top10=beam, bert4rec_top10=bert_items)


def audit_beam(model, queries):
    exact_hits = beam_hits = exact_only = beam_only = 0
    for history, target in queries:
        in_exact = target in exact_order(model, history)[:10]
        in_beam = target in model.recommend(history, 10)
        exact_hits += in_exact
        beam_hits += in_beam
        exact_only += in_exact and not in_beam
        beam_only += in_beam and not in_exact
    return dict(queries=len(queries), exact_hits=exact_hits, beam_hits=beam_hits,
                exact_only=exact_only, beam_only=beam_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=Path('weights/tiger.pt'))
    parser.add_argument('--beam-size', type=int)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--query', type=int, help='номер запроса, начиная с 1')
    args = parser.parse_args()
    catalog, _, splits = load_data(Path('data'), (args.split,))
    queries = splits[args.split]
    model = TIGER.load(args.weights)
    if args.beam_size is not None:
        if args.beam_size < 1:
            parser.error('ширина луча должна быть положительной')
        model.beam_size = args.beam_size
    bert = load_baseline('bert4rec', Path('checkpoints'), catalog)
    if args.query is None:
        result = audit_beam(model, queries)
        first = inspect_query(model, bert, *queries[0]) if queries else None
        result['first_query'] = dict(query_index=0, **first) if first else None
    else:
        if not 1 <= args.query <= len(queries):
            parser.error(f'номер запроса должен быть от 1 до {len(queries)}')
        result = inspect_query(model, bert, *queries[args.query - 1])
        result['query_index'] = args.query - 1
    print(json.dumps(dict(split=args.split, beam_size=model.beam_size, **result), indent=2))


if __name__ == '__main__':
    main()
