"""Rank distinct answer hypotheses using support from grouped source passages."""

import torch
from torch import nn
from torch.nn import functional as F


class EvidenceSetRanker(nn.Module):
    def __init__(self, width, *, grouped=True, source_context=False, witness_start=None):
        super().__init__()
        self.grouped = grouped
        self.source_context = source_context
        self.witness_start = witness_start
        self.local = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.compatibility = nn.Linear(64, 1)
        self.aggregate = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 1))
        self.no_answer = nn.Linear(32, 1)
        if witness_start is not None:
            self.witness_gain = nn.Sequential(nn.Linear(width - witness_start, 12), nn.SiLU(), nn.Linear(12, 1))

    def forward(self, features, answers, sources, valid):
        rows, size = answers.shape
        h = self.local(features)
        active = valid.unsqueeze(-1)
        if self.source_context:
            index = sources.clamp_min(0).unsqueeze(-1).expand_as(h)
            source_features = torch.full_like(h, -10000.).scatter_reduce(
                1, index, h.masked_fill(~active, -10000.), reduce="amax")
            present = source_features[:, :, :1] > -10000.
            context = source_features.masked_fill(~present, 0.).sum(dim=1) / present.sum(dim=1).clamp_min(1)
        else:
            context = (h * active).sum(dim=1) / active.sum(dim=1).clamp_min(1)
        scores = self.compatibility(torch.cat((h, context[:, None].expand_as(h)), dim=-1)).squeeze(-1)
        answer_index = answers.clamp_min(0)
        if self.grouped:
            grouping = answer_index * size + sources.clamp_min(0)
            evidence = scores.new_full((rows, size * size), -10000.).scatter_reduce(
                1, grouping, scores.masked_fill(~valid, -10000.), reduce="amax")
            support = evidence.reshape(rows, size, size)
            visible = support > -10000.
            count = visible.sum(dim=-1)
            maximum = support.max(dim=-1).values
            average = (support.masked_fill(~visible, 0.).sum(dim=-1) / count.clamp_min(1))
            stats = torch.stack((maximum.clamp_min(-40.), average, count.float().log1p()), dim=-1)
            answer_scores = maximum + self.aggregate(stats).squeeze(-1)
        else:
            answer_scores = scores.new_full((rows, size), -10000.).scatter_reduce(
                1, answer_index, scores.masked_fill(~valid, -10000.), reduce="amax")
            count = scores.new_zeros((rows, size)).scatter_add(1, answer_index, valid.float())
        if self.witness_start is not None:
            witness = features[:, :, self.witness_start:]
            supported = valid & (witness[:, :, 1] > 0)
            gain = self.witness_gain(witness).squeeze(-1).sigmoid() * 2.
            uplift = scores.new_zeros((rows, size)).scatter_reduce(
                1, answer_index, gain.masked_fill(~supported, 0.), reduce="amax")
            answer_scores = answer_scores + uplift
        null = self.no_answer(context)
        return answer_scores.masked_fill(count == 0, -10000.), null.squeeze(-1), count


def answer_labels(answers, exact, valid):
    labels = torch.zeros_like(answers, dtype=torch.float32)
    labels.scatter_reduce_(1, answers.clamp_min(0), (exact & valid).float(), reduce="amax")
    return labels.bool()


def set_loss(scores, null, count, labels):
    # Gold aliases remain separate alternatives. Missing gold support supervises the null hypothesis.
    abstain = ~labels.any(dim=1)
    gold = torch.cat((scores, null[:, None]), dim=1)
    positive = torch.cat((labels, abstain[:, None]), dim=1)
    marginal = gold.logsumexp(dim=1) - gold.masked_fill(~positive, -10000.).logsumexp(dim=1)
    answered = scores.max(dim=1).values
    sufficiency = F.binary_cross_entropy_with_logits(answered - null, (~abstain).float())
    return marginal.mean() + .25 * sufficiency


def contrastive_loss(scores, null, count, labels, objective):
    """Compare strengthening exact answers, separating competing candidates, and both."""
    loss = set_loss(scores, null, count, labels)
    has_gold = labels.any(dim=1)
    best_gold = scores.masked_fill(~labels, -10000.).max(dim=1).values
    if objective in ("strengthen", "combined"):
        positive = F.softplus(1. - best_gold + null)
        loss = loss + .35 * (positive * has_gold).sum() / has_gold.sum().clamp_min(1)
    if objective in ("separate", "combined"):
        wrong = (count > 0) & ~labels
        best_wrong = scores.masked_fill(~wrong, -10000.).max(dim=1).values
        has_pair = wrong.any(dim=1) & has_gold
        separated = F.softplus(1. - best_gold + best_wrong)
        loss = loss + .35 * (separated * has_pair).sum() / has_pair.sum().clamp_min(1)
    return loss
