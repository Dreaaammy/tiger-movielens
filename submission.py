"""Обучение, сохранение и загрузка TIGER"""
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self

import torch

from beam import beam_search, catalog_children, search_catalog
from tiger_transformer import CodeTransformer, next_item_examples
from token_context import TokenContext
from tokenizer import RQVAE, Code, make_semantic_ids, residual_quantize, train_tokenizer

__all__ = ['TIGER', 'RQVAE', 'beam_search', 'make_semantic_ids', 'next_item_examples', 'residual_quantize']


class TIGER:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.beam_size = 40
        self.transition_window = 64
        self.transition_strength = 2.0
        self.context: TokenContext | None = None
        self.transformer: CodeTransformer | None = None
        self.losses: list[float] = []
        self.tokenizer: RQVAE | None = None
        self.semantic_ids: dict[int, Code] = {}
        self.item_by_id: dict[Code, int] = {}

    def fit_tokenizer(self, catalog: dict[int, list[float]], epochs: int = 40,
                      entries: int = 32) -> None:
        self.tokenizer, self.semantic_ids = train_tokenizer(catalog, self.seed, epochs, entries)
        self.item_by_id = {code: item for item, code in self.semantic_ids.items()}
        # Даже при тех же item_id новые коды могут обозначать другие фильмы
        self.transformer = self.context = None
        self.losses = []

    def fit(self, catalog: dict[int, list[float]], histories: list[list[int]],
            epochs: int = 1) -> Self:
        """Обучить токенизатор на признаках, а Transformer на историях"""
        self.fit_tokenizer(catalog)
        if not self.semantic_ids:
            return self
        torch.manual_seed(self.seed)
        self._build_generator()
        rows = [torch.tensor([self.row_by_item[i] for i in history], dtype=torch.long)
                for history in histories if history]
        self.losses = self.transformer.fit_histories(rows, self.code_table, epochs)
        self.context.fit(rows, self.transformer, self.code_table, self.transition_window)
        return self

    def _build_generator(self) -> None:
        self.children = catalog_children(self.item_by_id)
        items = sorted(self.semantic_ids)
        self.row_by_item = {item: row for row, item in enumerate(items, start=1)}
        codes = [self.semantic_ids[item] for item in items]
        self.code_table = torch.tensor([(0,) * len(codes[0]), *codes])
        levels, entries, _ = self.tokenizer.codebooks.shape
        sizes = [entries] * levels + [1 + max(code[-1] for code in codes)]
        self.transformer = CodeTransformer(sizes).eval()
        self.context = TokenContext(codes, sizes)

    def save(self, path: Path) -> None:
        state = dict(seed=self.seed, ids=self.semantic_ids, losses=self.losses,
                     beam_size=self.beam_size, transition_window=self.transition_window,
                     transition_strength=self.transition_strength)
        for name in ('tokenizer', 'transformer', 'context'):
            module = getattr(self, name)
            state[name] = module.state_dict() if module is not None else None
        path = Path(path)
        # Параллельный читатель видит либо прежний, либо полностью записанный файл
        with TemporaryDirectory(dir=path.parent) as stage:
            checkpoint = Path(stage) / path.name
            torch.save(state, checkpoint)
            checkpoint.replace(path)

    @classmethod
    def load(cls, path: Path) -> Self:
        state = torch.load(path, weights_only=True, map_location='cpu')
        model = cls(seed=state['seed'])
        model.beam_size = state.get('beam_size', model.beam_size)
        model.transition_window = state.get('transition_window', model.transition_window)
        model.transition_strength = state.get('transition_strength', model.transition_strength)
        model.semantic_ids = state['ids']
        model.item_by_id = {code: i for i, code in model.semantic_ids.items()}
        # Создание пустых слоёв при загрузке не должно сдвигать RNG вызывающего кода
        with torch.random.fork_rng(devices=[]):
            if state['tokenizer'] is not None:
                weights = state['tokenizer']
                levels, entries, latent = weights['codebooks'].shape
                model.tokenizer = RQVAE(weights['encoder.0.weight'].size(1), latent, levels, entries)
                model.tokenizer.load_state_dict(weights)
                model.tokenizer.eval()
            if state['transformer'] is not None:
                model._build_generator()
                model.transformer.load_state_dict(state['transformer'])
                if state.get('context') is None:
                    model.context = None
                else:
                    model.context.load_state_dict(state['context'])
        model.losses = state['losses']
        return model

    def recommend(self, history: list[int], k: int) -> list[int]:
        """Вернуть min(k, len(catalog)) разных ID по убыванию оценки"""
        return self._rank(history, k)

    def recommend_with_trace(self, history: list[int], k: int) -> tuple[list[int], list[list[Code]]]:
        trace = []
        ranked = self._rank(history, k, trace)
        return ranked, trace

    @torch.inference_mode()
    def token_scorer(self, history: list[int]) -> Callable[[list[Code]], torch.Tensor]:
        """Закодировать историю один раз и вернуть логиты для батча префиксов"""
        if self.transformer is None:
            raise RuntimeError('call fit before requesting recommendations')
        rows = [self.row_by_item[i] for i in history]
        encoded = self.transformer.encode(self.code_table[rows].unsqueeze(0))[:, -1]
        features = self.context.query_features(rows) if self.context is not None else None

        @torch.inference_mode()
        def step(prefixes: list[Code]) -> torch.Tensor:
            tokens = torch.tensor(prefixes, dtype=torch.long)
            logits = self.transformer.next_logits(encoded.expand(len(tokens), -1), tokens)
            if features is not None:
                logits = logits + self.context.token_bias(prefixes, features, self.transition_strength)
            return logits
        return step

    def _rank(self, history: list[int], k: int, trace=None) -> list[int]:
        k = min(k, len(self.semantic_ids))
        if k <= 0:
            return []
        step = self.token_scorer(history)
        # У каждого префикса есть потомок, поэтому ширины >= k достаточно на всех шагах
        codes = search_catalog(step, self.children, max(self.beam_size, k), k, trace)
        return [self.item_by_id[code] for code in codes]
