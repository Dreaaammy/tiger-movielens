import torch

from inspect_search import exact_order
from submission import TIGER
from token_context import TokenContext, count_transitions


def test_transitions_respect_history_and_distance():
    histories = [torch.tensor([1, 2, 3]), torch.tensor([3, 1])]
    counts = count_transitions(histories, n_items=4, window=2)
    expected = torch.zeros(4, 4)
    expected[1, 2] = expected[2, 3] = expected[3, 1] = 1
    expected[1, 3] = 0.5
    torch.testing.assert_close(counts, expected)
    assert count_transitions(histories, 4, window=1)[1, 3] == 0


def test_training_features_match_each_query_prefix():
    ctx = TokenContext([(0, 0), (0, 1), (2, 0)], [3, 2])
    ctx._set_frequency(torch.tensor([1., 6., 3., 1.]))
    ctx.table = torch.arange(ctx.children.size(0) * len(ctx.paths)).reshape(len(ctx.paths), -1).half()
    history = [1, 2, 1, 3, 2]
    rows = torch.tensor(history)
    recent = ctx._recent(ctx.table, rows)
    seen = ctx._seen(rows, torch.tensor([True, True, False, True, False]))
    for end in range(1, len(rows) + 1):
        expected = torch.stack((recent[end - 1], seen[end - 1]), dim=1)
        actual = ctx.query_features(history[:end])
        torch.testing.assert_close(actual, expected)
        assert actual.isfinite().all()
    assert ctx.query_features([]).count_nonzero() == 0


def test_calibration_excludes_own_users_transitions():
    model = TIGER(7).fit({2: [0.], 4: [1.]}, [[2, 4, 2, 4]], epochs=1)
    # У единственного пользователя второй фолд пуст. Признак переходов всегда ноль
    assert model.context.weights[:, 0].count_nonzero() == 0
    assert model.context.table.count_nonzero() > 0


def test_contextual_beam_equals_exhaustive_order_and_survives_reload(tmp_path):
    catalog = {2: [0.], 4: [0.], 6: [1.], 8: [2.]}
    model = TIGER(7).fit(catalog, [[2, 6, 8, 4], [2, 6, 4, 8]] * 2, epochs=2)
    model.save(tmp_path / 'model.pt')
    loaded = TIGER.load(tmp_path / 'model.pt')
    for history in ([], [2, 6, 2], list(catalog)):
        expected = exact_order(model, history)
        assert model.recommend(history, len(catalog)) == expected
        assert loaded.recommend(history, len(catalog)) == expected
        assert set(expected) == set(catalog)
        logits = loaded.token_scorer(history)([()])
        assert logits.shape[1] == len(loaded.tokenizer.codebooks[0])
        assert logits.isfinite().all()


def test_seen_film_has_finite_mass_above_float32_integer_precision():
    ctx = TokenContext([(0,), (1,)], [2])
    count = 2 ** 24  # float32 округляет count + 1 обратно до count
    ctx._set_frequency(torch.tensor([1, count, 1]))
    ctx.table = torch.zeros(len(ctx.paths), len(ctx.children))
    node = ctx.nodes[(0,)]
    batch = ctx._seen(torch.tensor([1]), torch.tensor([True]))
    query = ctx.query_features([1, 1])
    expected = -torch.tensor(count + 1, dtype=torch.float64).log().float()
    torch.testing.assert_close(batch[0, node], expected)
    torch.testing.assert_close(query[node, 1], expected)
