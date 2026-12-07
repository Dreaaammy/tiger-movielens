"""Авторегрессионная модель истории и семантического кода фильма"""
import math
from collections.abc import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

USERS_PER_BATCH = 8


def next_item_examples(histories: list[list[int]]) -> Iterator[tuple[list[int], int]]:
    """Выдать следующий фильм для каждого непустого префикса"""
    for items in histories:
        for t in range(1, len(items)):
            yield items[:t], items[t]


def causal_mask(n: int) -> Tensor:
    return torch.ones(n, n, dtype=torch.bool).triu(1)


class CodeTransformer(nn.Module):
    def __init__(self, sizes: list[int], width: int = 64):
        super().__init__()
        self.register_buffer('offsets', torch.tensor([0, *sizes[:-1]]).cumsum(0))
        self.embedding = nn.Embedding(sum(sizes), width)
        self.start = nn.Parameter(torch.zeros(width))
        self.register_buffer('frequencies', 10000 ** (-torch.arange(0, width, 2) / width))
        layer_args = dict(d_model=width, nhead=2, dim_feedforward=2 * width, dropout=0.1,
                          batch_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoderLayer(**layer_args)
        self.decoder = nn.TransformerEncoderLayer(**layer_args)
        self.heads = nn.ModuleList(nn.Linear(width, size) for size in sizes)

    def encode(self, codes: Tensor) -> Tensor:
        """Контекст после каждого фильма; позиция 0 соответствует пустой истории"""
        x = self.embedding(codes + self.offsets).sum(dim=2) / math.sqrt(len(self.heads))
        x = torch.cat([self.start.expand(len(x), 1, -1), x], dim=1)
        angles = torch.arange(x.size(1))[:, None] * self.frequencies
        pos = torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1)
        return self.encoder(x + pos, src_mask=causal_mask(x.size(1)))

    def decode(self, context: Tensor, prefix: Tensor) -> Tensor:
        previous = self.embedding(prefix + self.offsets[:prefix.size(1)])
        x = torch.cat([context[:, None], previous], dim=1)
        return self.decoder(x, src_mask=causal_mask(x.size(1)))

    def next_logits(self, context: Tensor, prefix: Tensor) -> Tensor:
        hidden = self.decode(context, prefix)
        return self.heads[prefix.size(1)](hidden[:, -1])

    def batch_loss(self, rows: Tensor, code_table: Tensor) -> tuple[Tensor, int]:
        # У строки 0 роль правого паддинга. Маска внимания скрывает весь хвост
        target_rows = rows[:, 1:]
        valid = target_rows.ne(0)
        contexts = self.encode(code_table[rows[:, :-1]])[:, 1:][valid]
        targets = code_table[target_rows[valid]]
        # Декодер видит только предыдущие токены цели
        hidden = self.decode(contexts, targets[:, :-1])
        losses = [F.cross_entropy(head(hidden[:, i]), targets[:, i])
                  for i, head in enumerate(self.heads)]
        return torch.stack(losses).mean(), len(targets)

    def fit_histories(self, sequences: list[Tensor], table: Tensor, epochs: int) -> list[float]:
        self.train()
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        # Соседние по длине истории требуют меньше паддинга. Перемешиваем батчи
        sequences = sorted((s for s in sequences if len(s) > 1), key=len)
        batches = [pad_sequence(sequences[i:i + USERS_PER_BATCH], batch_first=True)
                   for i in range(0, len(sequences), USERS_PER_BATCH)]
        curve = []
        for _ in range(epochs):
            total, count = 0., 0
            for index in torch.randperm(len(batches)).tolist():
                loss, n = self.batch_loss(batches[index], table)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.item() * n
                count += n
            if count:
                curve.append(total / count)
        self.eval()
        return curve
