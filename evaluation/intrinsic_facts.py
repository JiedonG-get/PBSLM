"""Independent worlds for measuring facts stored in model weights."""

from dataclasses import dataclass
import re

import torch


VALUES = 16
UNKNOWN = VALUES
REGIONS = 16
CORPUS_FORMAT = "pbslm.intrinsic.facts.v1"

TEMPLATES = {
    "train": ("For R{r:02d} site {s:03d}, give its {a} code.",
              "Read the {a} code for site {s:03d} in R{r:02d}."),
    "validate": ("Which {a} value is assigned to R{r:02d} facility {s:03d}?",),
    "test": ("At facility {s:03d} of R{r:02d}, what is the registered {a} number?",
             "区域R{r:02d}的站点{s:03d}，{a}编号是多少？"),
}
DIVERSE = (
    "In region R{r:02d} the {a} for location {s:03d} is what?",
    "Station {s:03d} in R{r:02d}. Please return the {a} identifier.",
    "ID {s:03d}, region R{r:02d}. Look for the code of type {a}.",
    "站点{s:03d}属于区域R{r:02d}。请给出{a}值。",
    "请查询区域R{r:02d}中编号{s:03d}地点的{a}。",
    "区域R{r:02d}，地点{s:03d}的{a}应该是什么？",
)
ATTRIBUTES = ("colour", "access", "route")


@dataclass(frozen=True)
class Examples:
    tokens: torch.Tensor
    last: torch.Tensor
    answers: torch.Tensor
    kinds: tuple[str, ...]
    sites: torch.Tensor
    properties: torch.Tensor
    roles: torch.Tensor

    def to(self, device):
        return Examples(self.tokens.to(device), self.last.to(device), self.answers.to(device), self.kinds,
                        self.sites.to(device), self.properties.to(device), self.roles.to(device))


def world(seed, sites):
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(VALUES, (sites, 2), generator=generator)
    offsets = torch.randint(VALUES, (REGIONS,), generator=generator)
    data = {}
    for site in range(sites):
        region = site % REGIONS
        for attr in range(2):
            fact = (region, site, ATTRIBUTES[attr])
            label = int(labels[site, attr])
            for split in TEMPLATES:
                data.setdefault(split, []).append((*fact, label, "random"))
        route = (int(offsets[region]) + site // REGIONS) % VALUES
        if (site // REGIONS + region) % 5 == 0:
            for split in ("validate", "test"):
                data[split].append((region, site, "route", route, "rule"))
        else:
            data["train"].append((region, site, "route", route, "rule_example"))
    for index in range(sites):
        region = index % REGIONS
        for band, split in enumerate(TEMPLATES, start=1):
            # Each split contains equally plausible wrong entity/region pairs.
            site = index if index % 2 else index + sites * band
            wrong_region = (region + 1 + band) % REGIONS
            data[split].append((wrong_region, site, ATTRIBUTES[index % 3], UNKNOWN, "unknown"))
    return data


def encode(tokenizer, facts, split, *, diverse=False):
    sequences, answers, kinds, sites, properties, roles = [], [], [], [], [], []
    forms = DIVERSE if diverse and split == "train" else TEMPLATES[split]
    for region, site, attr, answer, kind in facts:
        for form in forms:
            text = form.format(r=region, s=site, a=attr)
            encoded = tokenizer.encode_with_offsets(text)
            sequences.append(encoded.ids)
            region_match = re.search(r"R[0-9]+", text)
            site_match = next(item for item in re.finditer(r"[0-9]+", text) if item.start() >= region_match.end()
                              or item.end() <= region_match.start())
            spans = (site_match.span(), region_match.span(), (text.index(attr), text.index(attr) + len(attr)))
            roles.append([
                next((role for role, (left, right) in enumerate(spans, 1) if start < right and left < end), 0)
                for start, end in encoded.offsets
            ])
            answers.append(answer)
            kinds.append(kind)
            sites.append(site if kind != "unknown" else -1)
            properties.append(ATTRIBUTES.index(attr))
    lengths = torch.tensor([len(ids) for ids in sequences])
    padded = torch.zeros((len(sequences), int(lengths.max())), dtype=torch.long)
    targets = torch.full_like(padded, -100)
    for row, ids in enumerate(sequences):
        padded[row, :len(ids)] = torch.tensor(ids)
        targets[row, :len(ids)] = torch.tensor(roles[row])
    return Examples(padded, lengths - 1, torch.tensor(answers), tuple(kinds),
                    torch.tensor(sites), torch.tensor(properties), targets)
