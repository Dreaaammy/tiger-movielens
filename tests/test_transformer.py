import torch
from torch.nn import functional as F

from submission import TIGER, next_item_examples
from tiger_transformer import CodeTransformer


def test_nonempty_prefixes():
    histories = [[], [5], [2, 2, 9], [7, 9]]
    assert list(next_item_examples(histories)) == [([2], 2), ([2, 2], 9), ([7], 9)]


@torch.inference_mode()
def test_packed_loss_matches_separate_prefixes():
    torch.manual_seed(7)
    model = CodeTransformer([3, 2], width=8).eval()
    table = torch.tensor([[0, 0], [1, 0], [1, 1], [2, 0]])
    histories = [[2, 3, 1, 2], [1, 2]]
    rows = torch.tensor([[2, 3, 1, 2], [1, 2, 0, 0]])
    packed, count = model.batch_loss(rows, table)
    losses = []
    for history, item in next_item_examples(histories):
        context = model.encode(table[history][None])[:, -1]
        target = table[item][None]
        for pos in range(target.size(1)):
            logits = model.next_logits(context, target[:, :pos])
            losses.append(F.cross_entropy(logits, target[:, pos]))
    assert count == len(losses) // 2 == 4
    torch.testing.assert_close(packed, torch.stack(losses).mean())


def test_overfit_and_restore(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog = {2: [0., 1.], 9: [0., 1.]}
    model = TIGER(seed=7)
    assert model.fit(catalog, [[2, 9] * 5, [9, 2] * 5], epochs=60) is model
    assert model.losses[-1] < model.losses[0]
    model.beam_size = 7
    model.save(tmp_path / 'tiger.pt')
    rng_before_load = torch.get_rng_state()
    loaded = TIGER.load(tmp_path / 'tiger.pt')
    assert torch.equal(torch.get_rng_state(), rng_before_load)
    assert loaded.beam_size == model.beam_size
    with torch.inference_mode():
        for item, target in [(2, 9), (9, 2)]:
            prefix = torch.empty(1, 0, dtype=torch.long)
            codes = model.code_table[[model.row_by_item[item]]].unsqueeze(0)
            context = model.transformer.encode(codes)[:, -1]
            restored = loaded.transformer.encode(codes)[:, -1]
            for token in model.semantic_ids[target]:
                logits = model.transformer.next_logits(context, prefix)
                torch.testing.assert_close(logits, loaded.transformer.next_logits(restored, prefix))
                assert logits.argmax(1).item() == token
                prefix = torch.cat([prefix, torch.tensor([[token]])], dim=1)


def test_interrupted_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
    import pytest

    model = TIGER().fit({}, [])
    target = tmp_path / 'model.pt'
    model.save(target)
    original = target.read_bytes()

    def interrupted(state, path):
        path.write_bytes(b'partial')
        raise OSError('simulated write failure')

    monkeypatch.setattr(torch, 'save', interrupted)
    with pytest.raises(OSError, match='simulated write failure'):
        model.save(target)
    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]
