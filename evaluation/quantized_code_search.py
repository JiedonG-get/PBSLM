"""Score passage codes directly using query-specific centroid lookup tables."""

import torch
import triton
import triton.language as tl

from evaluation.quantize_dense_memory_index import QuantizedDenseIndex


@triton.jit
def score_codes(codes, tables, scores, total, start, count, fields: tl.constexpr, tile: tl.constexpr):
    passage = tl.program_id(0) * tile + tl.arange(0, tile)
    query = tl.program_id(1)
    score = tl.full((tile,), 0., tl.float32)
    for field in range(fields):
        code = tl.load(codes + field * total + start + passage, mask=passage < count, other=0)
        score += tl.load(tables + (query * fields + field) * 256 + code.to(tl.int32))
    tl.store(scores + query * count + passage, score, mask=passage < count)


class DirectCodeIndex(QuantizedDenseIndex):
    """Keep GPU storage in the original code width and avoid decoding passage vectors."""

    def __init__(self, path, knowledge_sha256, encoder_sha256):
        super().__init__(path, knowledge_sha256, encoder_sha256)
        self.transposed_codes = self.codes.T.contiguous()
        del self.codes
        books = [self.centers]
        if self.residuals is not None:
            books.append(self.residuals)
        self.books = torch.cat(books).float()

    @torch.inference_mode()
    def search(self, queries, limit=20):
        words = len(self.ids)
        ceiling = min(limit, words)
        groups, _, width = self.centers.shape
        rotated = (queries.to(self.device, torch.float32) @ self.query_rotation.float()).reshape(-1, groups, width)
        tables = torch.einsum("bgd,gkd->bgk", rotated, self.books[:groups])
        if self.residuals is not None:
            residual = torch.einsum("bgd,gkd->bgk", rotated, self.books[groups:])
            tables = torch.cat((tables, residual), dim=1)
        tables = tables.contiguous()
        scores, positions = [], []
        for offset in range(0, words, 32768):
            count = min(32768, words - offset)
            batch = torch.empty((len(queries), count), dtype=torch.float32, device=self.device)
            score_codes[(triton.cdiv(count, 128), len(queries))](
                self.transposed_codes, tables, batch, words, offset, count, tables.shape[1], 128,
            )
            local = batch.topk(min(ceiling, count), dim=1)
            scores.append(local.values)
            positions.append(local.indices + offset)
        strongest = torch.cat(scores, dim=1).topk(ceiling, dim=1)
        ordered = torch.cat(positions, dim=1).gather(1, strongest.indices).cpu().numpy()
        return self.ids[ordered], strongest.values.cpu().numpy()
