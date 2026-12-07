"""Обучение RQ-VAE и взаимно однозначные коды каталога"""
from collections import Counter

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Code = tuple[int, ...]


def _nearest(residual: Tensor, book: Tensor) -> Tensor:
    distances = (residual[:, None, :] - book).square().sum(dim=-1)
    return distances.argmin(dim=1)


def residual_quantize(x: Tensor, codebooks: Tensor) -> tuple[Tensor, Tensor]:
    """По x[N,D] и codebooks[L,K,D] вернуть индексы [N,L] и суммы [N,D]"""
    residual = x
    quantized = torch.zeros_like(x)
    codes = []
    for book in codebooks:
        index = _nearest(residual, book)
        vector = book[index]
        codes.append(index)
        quantized = quantized + vector
        residual = residual - vector
    return torch.stack(codes, dim=1), quantized


def make_semantic_ids(item_codes: dict[int, Code]) -> dict[int, Code]:
    """Дополнить код номером фильма в группе, начиная с нуля"""
    seen = Counter()
    full_ids = {}
    for item in sorted(item_codes):
        code = item_codes[item]
        full_ids[item] = (*code, seen[code])
        seen[code] += 1
    return full_ids


class RQVAE(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int, levels: int, entries: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_dim, latent_dim), nn.ReLU(),
                                     nn.Linear(latent_dim, latent_dim))
        self.codebooks = nn.Parameter(torch.empty(levels, entries, latent_dim))
        nn.init.normal_(self.codebooks)
        self.decoder = nn.Linear(latent_dim, feature_dim)

    @torch.no_grad()
    def initialize_codebooks(self, features: Tensor) -> None:
        if not len(features):
            raise ValueError('initializing codebooks requires at least one film')
        residual = self.encoder(features)
        for book in self.codebooks:
            order = torch.randperm(len(residual))
            # Если фильмов меньше, чем центров, начальные центры циклически повторяются
            centers = residual[order[torch.arange(len(book)) % len(order)]]
            indices = _nearest(residual, centers)
            # Один шаг k-means. Пустая группа сохраняет начальный центр
            counts = torch.bincount(indices, minlength=len(book))
            sums = torch.zeros_like(centers).index_add_(0, indices, residual)
            means = sums / counts.clamp_min(1)[:, None]
            book.copy_(torch.where(counts[:, None] > 0, means, centers))
            residual = residual - book[_nearest(residual, book)]

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Вернуть восстановленные признаки, коды и потери квантования (скаляр)"""
        latent = self.encoder(features)
        codes, quantized = residual_quantize(latent, self.codebooks)
        residual = latent
        rq_loss = latent.new_zeros(())
        for level, book in enumerate(self.codebooks):
            vector = book[codes[:, level]]
            rq_loss = rq_loss + F.mse_loss(vector, residual.detach())
            rq_loss = rq_loss + 0.25 * F.mse_loss(residual, vector.detach())
            residual = residual - vector.detach()
        # Декодер получает квантованный вектор, градиент реконструкции идёт в энкодер
        straight_through = quantized.detach() + (latent - latent.detach())
        return self.decoder(straight_through), codes, rq_loss


def train_tokenizer(catalog, seed, epochs, entries):
    if not catalog:
        return None, {}
    torch.manual_seed(seed)
    items = sorted(catalog)
    features = torch.tensor([catalog[item] for item in items], dtype=torch.float32)
    tokenizer = RQVAE(features.size(1), latent_dim=16, levels=3, entries=min(entries, len(items)))
    tokenizer.initialize_codebooks(features)
    optimizer = torch.optim.Adam(tokenizer.parameters(), lr=1e-3)
    for _ in range(epochs):
        for indices in torch.randperm(len(items)).split(128):
            batch = features[indices]
            restored, _, rq_loss = tokenizer(batch)
            loss = F.mse_loss(restored, batch) + rq_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    tokenizer.eval()
    with torch.no_grad():
        codes, _ = residual_quantize(tokenizer.encoder(features), tokenizer.codebooks)
    ids = make_semantic_ids(dict(zip(items, map(tuple, codes.tolist()))))
    return tokenizer, ids
