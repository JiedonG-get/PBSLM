"""Rank live WordNet-backed concept candidates with prototypes or definitions."""

import json
import torch

from models.concept_context_encoder import ConceptContextEncoder, context_vectors
from models.concept_metric import ConceptMetric
from models.file_hash import file_sha256
from runtime.concept_memory import ACTIVE, DEFINITION, EXAMPLE, PREFIX, Binding, alias_candidates, concept_label, normalized


class ConceptProposer:
    def __init__(self, encoder, checkpoint, device="cpu", *, single_pass=None, gloss_checkpoint=None, gloss_limit=8):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["format"] != "pbslm.concept_metric.v1":
            raise ValueError("provide a compact concept metric checkpoint")
        self.encoder = ConceptContextEncoder(encoder, device)
        self.codes = saved["codes"]
        width = 3 * self.encoder.model.config.hidden_size
        self.metric = ConceptMetric(width, self.codes.shape[1]).eval()
        self.metric.load_state_dict(saved["weights"])
        self.positions = {f"wordnet3.0:{pos}:{offset}": index
                          for index, (pos, offset) in enumerate(saved["senses"])}
        self.single_pass = None
        if single_pass is not None:
            student = torch.load(single_pass, map_location="cpu", weights_only=True)
            if student["format"] != "pbslm.concept_single_pass.v1" or student["metric_sha256"] != file_sha256(checkpoint):
                raise ValueError("the single-pass projection belongs to a different concept metric")
            weight, bias = student["weight"], student["bias"]
            if tuple(weight.shape) != (width, self.codes.shape[1]) or tuple(bias.shape) != (self.codes.shape[1],):
                raise ValueError("the single-pass projection dimensions do not match the prototype bank")
            self.single_pass = weight, bias
        self.gloss_ranker = None
        self.gloss_limit = gloss_limit
        if gloss_checkpoint is not None:
            from models.concept_gloss_ranker import GlossRanker, share_frozen_stem

            if not 1 <= gloss_limit <= 64:
                raise ValueError("the definition scorer accepts one to 64 candidates")
            self.gloss_ranker = GlossRanker.restore(encoder, gloss_checkpoint, device)
            share_frozen_stem(self.encoder.model, self.gloss_ranker.encoder)

    def query_vector(self, rows):
        if self.single_pass is None:
            return self.metric(context_vectors(self.encoder, rows))
        weight, bias = self.single_pass
        visible = self.encoder.encode(rows).flatten(1)
        return torch.nn.functional.normalize(visible @ weight + bias, dim=1)

    def definitions(self, view, identity):
        descriptions = {}
        for relation, tag in ((DEFINITION, "definition"), (EXAMPLE, "example")):
            for target in view.row(identity, relation):
                sources = view.sources(identity, relation, target)
                if relation == EXAMPLE and not any(
                        source == "wordnet3.0" or source.startswith("wordnet3.0:") for source in sources):
                    continue
                name = view.db.execute("SELECT name FROM entities WHERE id=?", (target,)).fetchone()
                if name is not None and name[0].startswith(PREFIX):
                    record = json.loads(name[0][len(PREFIX):])
                    if len(record) == 3 and record[:2] == [tag, "en"]:
                        descriptions.setdefault(record[2], {"edge": [identity, relation, target], "sources": sources})
        return descriptions

    @torch.inference_mode()
    def propose(self, graph, tokens, position, *, form=None, part_of_speech=None):
        if not isinstance(tokens, list) or any(not isinstance(token, str) or not token.strip() for token in tokens):
            raise ValueError("provide a nonempty token list")
        if type(position) is not int or not 0 <= position < len(tokens):
            raise ValueError("provide a target token position inside the sentence")
        binding = Binding(form if form is not None else tokens[position], " ".join(tokens), "en", part_of_speech)
        with graph.snapshot() as view:
            resolved_form = normalized(binding.text)
            aliases = alias_candidates(view, "en", resolved_form, part_of_speech)
            active = []
            definitions = {}
            for identity in sorted(aliases):
                if identity not in view.row(identity, ACTIVE):
                    continue
                name, = view.db.execute("SELECT name FROM entities WHERE id=?", (identity,)).fetchone()
                key = concept_label(name)
                if key in self.positions:
                    active.append((identity, key, self.positions[key]))
                if self.gloss_ranker is not None and (descriptions := self.definitions(view, identity)):
                    definitions[identity] = (key, descriptions)
            version = view.version
        candidates = []
        if active:
            semantic = self.query_vector([(tokens, position)])[0]
            # Positive per-prototype scale factors cancel in normalized cosine similarity.
            compact = self.codes[[index for _, _, index in active]].float()
            scores = torch.nn.functional.normalize(compact, dim=1) @ semantic
            candidates = [{"concept": identity, "key": key, "score": score}
                          for (identity, key, _), score in zip(active, scores.tolist(), strict=True)]
        candidates.sort(key=lambda row: (-row["score"], row["concept"]))
        if definitions:
            from models.concept_gloss_ranker import mark

            previous = {row["concept"]: row for row in candidates}
            prioritised = sorted(definitions, key=lambda identity: (-previous.get(identity, {}).get("score", -2.), identity))
            batch = [(identity, definition) for identity in prioritised[:self.gloss_limit]
                     for definition in sorted(definitions[identity][1])[:4]]
            scores = []
            request = mark(tokens, position)
            for start in range(0, len(batch), 64):
                chunk = batch[start:start + 64]
                scores.extend(self.gloss_ranker([request] * len(chunk), [gloss for _, gloss in chunk]).tolist())
            best = {}
            for (identity, gloss), score in zip(batch, scores, strict=True):
                if identity not in best or score > best[identity]["score"]:
                    best[identity] = {"concept": identity, "key": definitions[identity][0],
                                      "score": score, "prototype_score": previous.get(identity, {}).get("score"),
                                      "definition_evidence": definitions[identity][1][gloss]}
            candidates = list(best.values())
            candidates.sort(key=lambda row: (-row["score"], row["concept"]))
            return {"status": "proposal", "scorer": "gloss", "version": version, "candidates": candidates,
                    "eligible_definitions": len(definitions), "scored_definitions": len(batch)}
        return {"status": "proposal" if candidates else "no_prototype", "version": version, "candidates": candidates}
