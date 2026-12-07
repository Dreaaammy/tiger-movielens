"""Лучевой поиск по префиксам семантических кодов каталога"""
from collections.abc import Callable

import torch
from torch import Tensor

Code = tuple[int, ...]


def catalog_children(codes) -> dict[Code, list[int]]:
    children = {}
    for code in codes:
        for i, token in enumerate(code):
            children.setdefault(code[:i], set()).add(token)
    return {prefix: sorted(tokens) for prefix, tokens in children.items()}


def search_catalog(batch_step, children, beam_size, k, trace=None) -> list[Code]:
    if not children or beam_size <= 0 or k <= 0:
        return []
    beam = [(0., ())]
    while beam[0][1] in children:
        prefixes = [prefix for _, prefix in beam]
        # Нормализация по всему словарю до отбора продолжений
        log_probs = batch_step(prefixes).log_softmax(dim=-1).tolist()
        candidates = [(score + probs[token], (*prefix, token))
                      for (score, prefix), probs in zip(beam, log_probs)
                      for token in children[prefix]]
        candidates.sort(key=lambda pair: (-pair[0], pair[1]))
        beam = candidates[:beam_size]
        if trace is not None:
            trace.append([prefix for _, prefix in beam])
    return [code for _, code in beam[:k]]


def beam_search(step: Callable[[Code], Tensor], valid_ids: list[Code],
                beam_size: int, k: int) -> list[Code]:
    """Найти полные коды из каталога, начиная с префикса ()"""
    def batch_step(prefixes):
        return torch.stack([step(prefix) for prefix in prefixes])

    return search_catalog(batch_step, catalog_children(valid_ids), beam_size, k)
