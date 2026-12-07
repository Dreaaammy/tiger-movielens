"""Поправка логитов по переходам и истории пользователя"""
import torch
from torch.nn import functional as F

RECENT_ITEMS = 3


def count_transitions(sequences, n_items, window):
    """Пара на расстоянии d получает вес 1/d. Строка 0 зарезервирована для паддинга"""
    counts = torch.zeros(n_items, n_items)
    for lag in range(1, window + 1):
        sequences = [s for s in sequences if len(s) > lag]
        if not sequences:
            break
        source = torch.cat([s[:-lag] for s in sequences])
        target = torch.cat([s[lag:] for s in sequences])
        counts.flatten().index_add_(0, source * n_items + target, torch.full((len(source),), 1 / lag))
    return counts


def fit_weights(observations):
    """Калибровка одной позиции кода по кросс-энтропии с L2"""
    logits, features, targets = [torch.cat(parts) for parts in zip(*observations)]
    weights = torch.zeros(features.size(-1), requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits + features @ weights, targets)
        loss = loss + weights.square().sum() / (2 * len(targets) ** 0.5)
        loss.backward()
        return loss

    optimizer.step(closure)
    return weights.detach()


class TokenContext:
    """paths хранит узлы кода фильма, children задаёт переходы между узлами"""
    def __init__(self, codes, sizes):
        self.sizes = sizes
        # Корень имеет индекс 1, индекс 0 обозначает отсутствующее продолжение
        self.nodes = {(): 1}
        paths = [[0] * len(sizes)]
        for code in codes:
            path = []
            for depth in range(1, len(code) + 1):
                node = self.nodes.setdefault(code[:depth], len(self.nodes) + 1)
                path.append(node)
            paths.append(path)
        self.paths = torch.tensor(paths)
        n_nodes = len(self.nodes) + 1
        self.children = torch.zeros(n_nodes, max(sizes), dtype=torch.long)
        self.parents = torch.zeros(n_nodes, dtype=torch.long)
        for prefix, node in self.nodes.items():
            if prefix:
                parent = self.nodes[prefix[:-1]]
                self.children[parent, prefix[-1]] = node
                self.parents[node] = parent
        self.weights = torch.zeros(len(sizes), 2)

    def _transition_bias(self, pairs):
        """Суммировать переходы в поддерево и учесть частоту узла среди соседей"""
        counts = torch.zeros(len(self.paths), len(self.children))
        for column in self.paths.T:
            counts.index_add_(1, column, pairs)
        totals = counts.sum(dim=0)
        siblings = self.children[self.parents]
        prior = (totals + 1) / (totals[siblings].sum(1) + siblings.ne(0).sum(1).clamp_min(1))
        return torch.log1p(counts / prior)

    def _set_frequency(self, frequency):
        # После 2/eps в float32 единица сглаживания теряется при сложении с массой
        total = frequency[1:].sum(dtype=torch.int64).item()
        dtype = torch.float64 if total >= 2 / torch.finfo(torch.float32).eps else torch.float32
        self.frequency = frequency.to(dtype)
        paths = self.paths[1:]
        weights = self.frequency[1:, None].expand_as(paths)
        # Запас единичной массы оставляет конечную оценку даже у просмотренного листа
        self.mass = 1 + torch.bincount(paths.flatten(), weights.flatten(), minlength=len(self.children))

    def _recent(self, table, source):
        """Среднее по трём последним фильмам с весами 1, 1/2, 1/3"""
        values = table[source].float()
        mixed = values.clone()
        norm = torch.ones(len(source))
        for lag in range(1, min(RECENT_ITEMS, len(source))):
            mixed[lag:] += values[:-lag] / (lag + 1)
            norm[lag:] += 1 / (lag + 1)
        return mixed / norm[:, None]

    def _seen(self, source, first_only):
        """Для каждого префикса истории учесть массу каждого фильма только при первом визите"""
        paths = self.paths[source]
        frequency = self.frequency[source] * first_only
        visits = self.mass.new_zeros(len(source), len(self.children))
        visits.scatter_add_(1, paths, frequency[:, None].expand_as(paths))
        return torch.log1p(-visits.cumsum(0) / self.mass).float()

    @torch.no_grad()
    def _examples(self, sequence, table, network, code_table):
        source, target = sequence[:-1], sequence[1:]
        codes = code_table[target]
        context = network.encode(code_table[source][None])[0, 1:]
        hidden = network.decode(context, codes[:, :-1])
        recent = self._recent(table, source)
        visited, first = set(), []
        for item in source.tolist():
            first.append(item not in visited)
            visited.add(item)
        seen = self._seen(source, torch.tensor(first))
        # Для каждого токена цели находим его соседей в каталоге
        parents = self.parents[self.paths[target]]
        for pos, head in enumerate(network.heads):
            nodes = self.children[parents[:, pos], :self.sizes[pos]]
            features = torch.stack((recent.gather(1, nodes), seen.gather(1, nodes)), dim=-1)
            yield head(hidden[:, pos]), features, codes[:, pos]

    def fit(self, sequences, network, code_table, window):
        groups = [sequences[::2], sequences[1::2]]
        pairs = [count_transitions(group, len(self.paths), window) for group in groups]
        frequencies = [torch.bincount(torch.cat(group), minlength=len(self.paths))
                       if group else torch.zeros(len(self.paths), dtype=torch.long) for group in groups]
        examples = [[] for _ in self.sizes]
        for i, group in enumerate(groups):
            # Статистика другой половины не содержит переход, для которого строится ответ
            table = self._transition_bias(pairs[1 - i])
            self._set_frequency(1 + frequencies[1 - i])
            for seq in group:
                if len(seq) > 1:
                    for bucket, example in zip(examples, self._examples(seq, table, network, code_table)):
                        bucket.append(example)
        for pos, bucket in enumerate(examples):
            if bucket:
                self.weights[pos] = fit_weights(bucket)
        self.table = self._transition_bias(pairs[0] + pairs[1]).half()
        self._set_frequency(1 + frequencies[0] + frequencies[1])

    def query_features(self, rows):
        if not rows:
            return torch.zeros(len(self.children), 2)
        recent = self._recent(self.table, rows[-RECENT_ITEMS:])[-1]
        unique = sorted(set(rows))
        paths = self.paths[unique]
        seen = torch.zeros_like(self.mass)
        seen.scatter_add_(0, paths.flatten(), self.frequency[unique, None].expand_as(paths).flatten())
        return torch.stack((recent, torch.log1p(-seen / self.mass).float()), dim=-1)

    def token_bias(self, prefixes, features, strength):
        pos = len(prefixes[0])
        parents = [self.nodes[p] for p in prefixes]
        nodes = self.children[parents, :self.sizes[pos]]
        w_transition, w_seen = self.weights[pos]
        return strength * w_transition * features[nodes, 0] + w_seen * features[nodes, 1]

    def state_dict(self):
        return dict(table=self.table, frequency=self.frequency, weights=self.weights)

    def load_state_dict(self, state):
        self.table, self.weights = state['table'], state['weights']
        self._set_frequency(state['frequency'])
