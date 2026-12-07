import torch
from torch.nn import functional as F

from submission import RQVAE, TIGER, make_semantic_ids, residual_quantize


def test_nearest_residual_and_tie():
    x = torch.tensor([[1.], [3.], [-1.]])
    books = torch.tensor([[[0.], [2.]], [[0.], [1.]]])
    codes, quantized = residual_quantize(x, books)
    assert codes.tolist() == [[0, 1], [1, 1], [0, 0]]
    torch.testing.assert_close(quantized, torch.tensor([[1.], [3.], [0.]]))


def test_collision_suffix_uses_numeric_item_order():
    assert make_semantic_ids({10: (4,), 3: (0,), 2: (4,)}) == {
        2: (4, 0), 3: (0, 0), 10: (4, 1)}


def test_gradient_paths():
    torch.manual_seed(42)
    x = torch.rand(12, 4)
    model = RQVAE(4, latent_dim=3, levels=2, entries=4)
    model.initialize_codebooks(x)
    restored, _, rq_loss = model(x)
    F.mse_loss(restored, x).backward(retain_graph=True)
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert model.decoder.weight.grad.abs().sum() > 0
    assert model.codebooks.grad is None

    model.zero_grad(set_to_none=True)
    rq_loss.backward()
    assert model.encoder[0].weight.grad.abs().sum() > 0
    assert (model.codebooks.grad.abs().sum(dim=(1, 2)) > 0).all()
    assert model.decoder.weight.grad is None


def test_small_catalog_roundtrip_and_repeatability():
    catalog = {19: [0., 1.], 2: [0., 1.], 40: [1., 0.]}
    model = TIGER(seed=7)
    model.fit_tokenizer(catalog, epochs=2)
    ids = model.semantic_ids.copy()
    assert ids[19][:-1] == ids[2][:-1]
    assert (ids[2][-1], ids[19][-1]) == (0, 1)
    assert all(model.item_by_id[ids[i]] == i for i in catalog)
    model.fit_tokenizer(dict(reversed(catalog.items())), epochs=2)
    assert ids == model.semantic_ids
    model.fit_tokenizer({})
    assert model.semantic_ids == model.item_by_id == {}


def test_more_centers_than_films():
    features = torch.tensor([[0.], [1.]])
    model = RQVAE(1, latent_dim=2, levels=2, entries=4)
    model.initialize_codebooks(features)
    restored, codes, loss = model(features)
    assert restored.shape == features.shape and codes.shape == (2, 2)
    assert model.codebooks.isfinite().all() and loss.isfinite()


def test_refitting_tokenizer_invalidates_old_generator_and_roundtrips(tmp_path):
    import pytest

    model = TIGER(7).fit({1: [1.], 2: [2.]}, [[1, 2]], epochs=1)
    model.fit_tokenizer({17: [1.], 23: [2.]}, epochs=2)
    model.save(tmp_path / 'tokenizer-only.pt')
    loaded = TIGER.load(tmp_path / 'tokenizer-only.pt')
    assert loaded.semantic_ids == model.semantic_ids
    assert loaded.transformer is None and loaded.context is None and loaded.losses == []
    for instance in (model, loaded):
        with pytest.raises(RuntimeError, match='fit'):
            instance.recommend([17], 1)
