"""Small learned models for codebooks, program proposals, weight generation, retrieval and updating."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from evaluation.learned_storage_data import PREFIX, PROGRAMS, SYMBOLS, WIDTH, addresses


SUFFIX = WIDTH - PREFIX
METHODS = ("vq", "program", "hyper", "retrieval", "ttt", "ar")


def tokens(values):
    return F.one_hot(values, SYMBOLS).float()


def cross_entropy(logits, labels):
    return F.cross_entropy(logits.reshape(-1, SYMBOLS), labels.reshape(-1))


class Codebook(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8 * SYMBOLS, 48), nn.SiLU(), nn.Linear(48, 24))
        self.codebook = nn.Embedding(64, 24)
        nn.init.normal_(self.codebook.weight, std=.18)
        self.decoder = nn.Sequential(nn.Linear(24, 64), nn.SiLU(), nn.Linear(64, 8 * SYMBOLS))
        self.prior = nn.Sequential(nn.Linear(PREFIX * SYMBOLS, 96), nn.SiLU(), nn.Linear(96, (SUFFIX // 8) * 64))

    def encode(self, y):
        embedded = self.encoder(tokens(y).reshape(len(y), WIDTH // 8, 8 * SYMBOLS))
        distances = (embedded.square().sum(dim=-1, keepdim=True) + self.codebook.weight.square().sum(dim=-1)
                     - 2 * embedded @ self.codebook.weight.T)
        indices = distances.argmin(dim=-1)
        return embedded, indices

    def decode(self, codes):
        latent = self.codebook(codes)
        return self.decoder(latent).reshape(len(codes), -1, SYMBOLS)

    def predict_codes(self, prefix):
        return self.prior(tokens(prefix).flatten(1)).reshape(len(prefix), SUFFIX // 8, 64)

    def loss(self, y, labels):
        embedded, indices = self.encode(y)
        selected = self.codebook(indices)
        straight_through = embedded + (selected - embedded).detach()
        logits = self.decoder(straight_through).reshape(len(y), WIDTH, SYMBOLS)
        alignment = F.mse_loss(selected, embedded.detach()) + .25 * F.mse_loss(embedded, selected.detach())
        prior = self.predict_codes(y[:, :PREFIX]).reshape(-1, 64)
        return cross_entropy(logits, y) + alignment + .25 * F.cross_entropy(prior, indices[:, PREFIX // 8:].reshape(-1))

    def forward(self, prefix):
        return self.decode(self.predict_codes(prefix).argmax(dim=-1))


class ProgramProposals(nn.Module):
    def __init__(self):
        super().__init__()
        self.propose = nn.Sequential(nn.Linear(PREFIX * SYMBOLS, 96), nn.SiLU(), nn.Linear(96, len(PROGRAMS)))
        self.fallback = nn.Sequential(nn.Linear(PREFIX * SYMBOLS, 48), nn.SiLU(), nn.Linear(48, SUFFIX * SYMBOLS))
        # The interpreter is fixed. Model gradients learn which three programs to execute.
        table = [list(range(WIDTH))] + [addresses(program).tolist() for program in PROGRAMS[1:]]
        self.register_buffer("addresses", torch.tensor(table, dtype=torch.long), persistent=False)

    def loss(self, y, labels):
        features = tokens(y[:, :PREFIX]).flatten(1)
        decoded = self.fallback(features).reshape(len(y), SUFFIX, SYMBOLS)
        return F.cross_entropy(self.propose(features), labels) + .5 * cross_entropy(decoded, y[:, PREFIX:])

    def forward(self, prefix):
        features = tokens(prefix).flatten(1)
        scores, proposed = self.propose(features).topk(3, dim=-1)
        program_addresses = self.addresses[proposed].clamp_max(PREFIX - 1)
        bound = prefix[:, None, :].expand(-1, 3, -1).gather(-1, program_addresses)
        mismatch = (bound[..., :PREFIX] != prefix[:, None]).sum(dim=-1)
        selected = (scores - 1.5 * mismatch * (proposed != 0)).argmax(dim=-1)
        row = torch.arange(len(prefix), device=prefix.device)
        predicted = bound[row, selected, PREFIX:]
        logits = tokens(predicted) * 6.
        fallback = self.fallback(features).reshape(len(prefix), SUFFIX, SYMBOLS)
        return torch.where((proposed[row, selected] == 0)[:, None, None], fallback, logits)


class Hypernetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.generate = nn.Sequential(nn.Linear(PREFIX * SYMBOLS, 96), nn.SiLU(), nn.Linear(96, 32 * SYMBOLS + SYMBOLS))
        self.positions = nn.Embedding(SUFFIX, 32)
        self.context = nn.Sequential(nn.Linear(PREFIX * SYMBOLS, 32), nn.Tanh())

    def forward(self, prefix):
        features = tokens(prefix).flatten(1)
        weights = self.generate(features)
        target = weights[:, :-SYMBOLS].reshape(len(prefix), 32, SYMBOLS)
        hidden = torch.tanh(self.positions.weight[None] + self.context(features)[:, None])
        return (hidden @ target) / sqrt(32.) + weights[:, None, -SYMBOLS:]

    def loss(self, y, labels):
        return cross_entropy(self(y[:, :PREFIX]), y[:, PREFIX:])


class LearnedRetrieval(nn.Module):
    def __init__(self, bank):
        super().__init__()
        self.register_buffer("bank", bank, persistent=False)
        self.encoder = nn.Sequential(nn.Linear(PREFIX * SYMBOLS, 80), nn.SiLU(), nn.Linear(80, 48))
        self.keys = nn.Parameter(torch.zeros(len(bank), 48))
        self.log_temperature = nn.Parameter(torch.tensor(2.))

    def routes(self, prefix):
        query = F.normalize(self.encoder(tokens(prefix).flatten(1)), dim=-1)
        anchors = F.normalize(self.encoder(tokens(self.bank[:, :PREFIX]).flatten(1)) + self.keys, dim=-1)
        return query @ anchors.T * self.log_temperature.exp().clamp(1., 80.)

    def forward(self, prefix):
        logits = self.routes(prefix)
        best = logits.argmax(dim=-1)
        return tokens(self.bank[best, PREFIX:]) * 6.

    def loss(self, y, labels):
        weights = self.routes(y[:, :PREFIX]).softmax(dim=-1)
        hard = F.one_hot(weights.argmax(dim=-1), len(self.bank)).to(weights.dtype)
        routes = weights + (hard - weights).detach()
        bank = tokens(self.bank[:, PREFIX:]).flatten(1)
        direct = (routes @ bank).reshape(len(y), SUFFIX, SYMBOLS)
        matches = (y[:, None, PREFIX:] == self.bank[None, :, PREFIX:]).float().mean(dim=-1)
        return cross_entropy(direct * 6., y[:, PREFIX:]) + .25 * F.cross_entropy(self.routes(y[:, :PREFIX]), matches.argmax(dim=-1))


class Autoregressive(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(SYMBOLS + 1, 32)
        self.recurrence = nn.GRU(32, 64, batch_first=True)
        self.head = nn.Linear(64, SYMBOLS)

    def features(self, prefix):
        return self.recurrence(self.embedding(prefix))

    def teacher(self, y):
        start = y.new_full((len(y), 1), SYMBOLS)
        return self.head(self.features(torch.cat((start, y[:, :-1]), dim=-1))[0])

    def loss(self, y, labels):
        return cross_entropy(self.teacher(y), y)

    def forward(self, prefix, update=False):
        start = prefix.new_full((len(prefix), 1), SYMBOLS)
        hidden, state = self.features(torch.cat((start, prefix), dim=-1))
        adjustment = self.adapt(hidden[:, :-1], prefix) if update else 0.
        pieces = []
        current = hidden[:, -1]
        for _ in range(SUFFIX):
            logits = self.head(current)
            if update:
                logits = logits + torch.bmm(current[:, None], adjustment).squeeze(1)
            pieces.append(logits)
            current, state = self.features_step(logits.argmax(dim=-1), state)
        return torch.stack(pieces, dim=1)

    def features_step(self, symbol, state):
        output, state = self.recurrence(self.embedding(symbol[:, None]), state)
        return output[:, 0], state

    def adapt(self, hidden, y):
        # Three gradient updates on individually observed prefixes with a zero initialized head.
        base = self.head(hidden)
        labels = tokens(y)
        update = hidden.new_zeros((len(y), hidden.shape[-1], SYMBOLS))
        for _ in range(3):
            error = (base + hidden @ update).softmax(dim=-1) - labels
            update = .99 * update - .75 * (hidden.transpose(1, 2) @ error) / y.shape[1]
        return update


def build(method, bank=None):
    if method == "retrieval":
        return LearnedRetrieval(bank)
    return {"vq": Codebook, "program": ProgramProposals, "hyper": Hypernetwork,
            "ttt": Autoregressive, "ar": Autoregressive}[method]()
