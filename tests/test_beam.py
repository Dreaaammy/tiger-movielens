import itertools

import torch

from submission import TIGER, beam_search


def test_normalization_and_pruning():
    logits = {(): [0., 0.], (0,): [0., 8.], (1,): [0., 0.]}
    def step(p):
        return torch.tensor(logits[p])

    codes = [(1, 0), (0, 0)]
    assert beam_search(step, codes, 2, 2) == [(1, 0), (0, 0)]
    assert beam_search(step, codes, 1, 2) == [(0, 0)]


def test_wide_beam_matches_joint_probability():
    codes = [(2, 2, 0), (1, 0, 2), (1, 2, 1), (0, 0, 0), (0, 0, 1)]
    generator = torch.Generator().manual_seed(7)
    prefixes = sorted({c[:i] for c in codes for i in range(len(c))})
    logits = {p: torch.randn(4, generator=generator, dtype=torch.float64) for p in prefixes}

    def probability(code):
        value = 1.
        for i, t in enumerate(code):
            value *= logits[code[:i]].softmax(0)[t].item()
        return value

    expected = sorted(codes, key=lambda c: (-probability(c), c))
    assert beam_search(logits.__getitem__, codes, len(codes), 20) == expected

    def tied(p):
        return torch.zeros(3)

    assert beam_search(tied, codes[::-1], 3, 10) == sorted(codes)[:3]
    assert beam_search(tied, [], 3, 10) == []
    assert beam_search(tied, codes, 3, 0) == []


def test_recommend_trace_and_edges(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog = {2: [0.], 19: [1.], 42: [1.], 77: [2.]}
    model = TIGER(7).fit(catalog, [[19, 2], [42, 77]], epochs=1)
    model.beam_size = 1
    for history, k in itertools.product(([], [2, 19, 42, 77]), (0, 2, 10)):
        ids, trace = model.recommend_with_trace(history, k)
        assert ids == model.recommend(history, k)
        assert len(ids) == len(set(ids)) == min(k, len(catalog))
        assert set(ids) <= catalog.keys()
        if k:
            assert len(trace) == len(next(iter(model.semantic_ids.values())))
            assert [model.item_by_id[code] for code in trace[-1][:k]] == ids
            for depth, beam in enumerate(trace, 1):
                assert all(len(p) == depth for p in beam)
                if depth > 1:
                    assert all(p[:-1] in trace[depth - 2] for p in beam)
    assert TIGER().fit({}, []).recommend([], 10) == []
    assert TIGER().fit({91: [1.]}, [[]]).recommend([], 10) == [91]
