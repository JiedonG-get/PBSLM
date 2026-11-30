"""Native PBSLM with local causal attention and a persistent recurrent state."""

from dataclasses import asdict, dataclass
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.duplex_acoustic import DuplexAcousticEncoder
from models.parallel_stream import CHECKPOINT_FORMAT as STREAM_FORMAT, StreamConfig, StreamModel
from models.duplex_video import DuplexVideoEncoder
from models.file_hash import file_sha256


CHECKPOINT_FORMAT = "pbslm.duplex.checkpoint.v1"
FRAME_SHAPE = (3, 24, 24)
AUDIO_SAMPLES = 4096
SAMPLE_RATE = 16000


@dataclass(frozen=True)
class DuplexConfig:
    vocab: int
    width: int = 256
    depth: int = 4
    heads: int = 4
    window: int = 192
    copy_window: int = 0
    action_count: int = 3
    learned_thoughts: bool = False
    sensory_policy: bool = False
    acoustic_context: bool = False
    split_stop: bool = False
    visual_transition: bool = False
    temporal_video: bool = False
    response_context: bool = False
    frame_columns: bool = False
    ffn_width: int | None = None

    def __post_init__(self):
        if min(self.vocab, self.width, self.depth, self.heads, self.window) < 1:
            raise ValueError("model dimensions must be positive")
        if self.ffn_width is not None and (type(self.ffn_width) is not int or self.ffn_width < 1):
            raise ValueError("the feed-forward width must be a positive integer")
        if self.split_stop and (self.action_count != 4 or not self.sensory_policy):
            raise ValueError("a separate stop projection requires the four-action sensory policy")
        if self.action_count not in (3, 4):
            raise ValueError("native action head must have three or four classes")
        if self.frame_columns and self.window < 3:
            raise ValueError("column tokens require an attention window of at least three tokens")
        if not 0 <= self.copy_window <= self.window:
            raise ValueError("copy window must fit the attention window")
        if self.width % (2 * self.heads) or self.window > 512:
            raise ValueError("each attention head must have even width and the window must be at most 512")


@dataclass(frozen=True)
class LayerState:
    key: torch.Tensor
    value: torch.Tensor
    memory: torch.Tensor


@dataclass(frozen=True)
class StreamState:
    position: int
    layers: tuple[LayerState, ...]


class DuplexBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.window = config.window
        self.norm = nn.RMSNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.write = nn.Linear(width, 2 * width, bias=False)
        self.memory_out = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.RMSNorm(width)
        ffn_width = config.ffn_width or 4 * width
        self.up = nn.Linear(width, ffn_width, bias=False)
        self.down = nn.Linear(ffn_width, width, bias=False)
        head_width = width // self.heads
        self.register_buffer("frequencies", 10000 ** (-torch.arange(0, head_width, 2) / head_width))
        half_lives = torch.logspace(math.log10(8), math.log10(2048), width)
        self.register_buffer("log_decay", -math.log(2) / half_lives)

    def _recur(self, normalized, previous, offsets):
        value, gate = self.write(normalized).float().chunk(2, dim=-1)
        writes = value.tanh() * gate.sigmoid() * (-self.log_decay.float().expm1())
        powers = (offsets[:, None] * self.log_decay.float()).exp()
        # Positions restart at each chunk. The slowest and fastest decay both remain
        # representable in FP32 for all supported chunk sizes.
        accumulated = (writes / powers).cumsum(dim=1)
        if previous is not None:
            accumulated = accumulated + previous.memory[:, None, :]
        memory = accumulated * powers
        return self.memory_out(memory.to(normalized.dtype)), memory[:, -1, :].contiguous()

    def forward(self, hidden, *, start, previous, keep_state):
        batch, length, width = hidden.shape
        normalized = self.norm(hidden)
        qkv = self.query_key_value(normalized).reshape(batch, length, 3, self.heads, -1)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        offsets = torch.arange(1, length + 1, device=hidden.device)
        angles = (offsets + (start - 1)).float()[:, None] * self.frequencies.float()
        # Keep the rotated tensors contiguous for fused SDPA kernels.
        cosine = angles.cos().to(query.dtype)
        sine = angles.sin().to(query.dtype)

        def rotate(tensor):
            left, right = tensor.chunk(2, dim=-1)
            return torch.cat((left * cosine - right * sine, right * cosine + left * sine), dim=-1)

        query = rotate(query)
        key = rotate(key)
        value = value.contiguous()
        mask = None
        if previous is not None:
            key = torch.cat((previous.key, key), dim=2)
            value = torch.cat((previous.value, value), dim=2)
            if length == 1:
                key = key[:, :, -self.window:, :]
                value = value[:, :, -self.window:, :]
            else:
                history = key.size(2) - length
                distance = history + offsets[:, None] - 1 - torch.arange(key.size(2), device=hidden.device)
                mask = (distance >= 0) & (distance < self.window)
        attention = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=previous is None,
        )
        projected_memory, memory = self._recur(normalized, previous, offsets)
        hidden = hidden + self.attention_out(attention.transpose(1, 2).reshape(batch, length, width))
        hidden = hidden + projected_memory
        hidden = hidden + self.down(F.gelu(self.up(self.ff_norm(hidden)), approximate="tanh"))
        state = None
        if keep_state:
            # A contiguous copy prevents a slice from retaining the full backing history.
            key = key[:, :, -self.window:, :].clone(memory_format=torch.contiguous_format)
            value = value[:, :, -self.window:, :].clone(memory_format=torch.contiguous_format)
            state = LayerState(key, value, memory)
        return hidden, state


class CopyHead(nn.Module):
    """Mix vocabulary generation with a causal, trained distribution over observed tokens."""

    def __init__(self, width):
        super().__init__()
        attention_width = max(16, width // 4)
        self.query = nn.Linear(width, attention_width, bias=False)
        self.key = nn.Linear(width, attention_width, bias=False)
        self.gate = nn.Linear(width, 1)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, hidden, base_logits, keys, ids, valid, *, return_alignment=False):
        query = self.query(hidden)
        scores = (keys * query[:, None, :]).sum(-1).float() / math.sqrt(query.shape[-1])
        positions = scores.masked_fill(~valid, -1e9).softmax(dim=-1) * valid
        copy = torch.zeros_like(base_logits, dtype=torch.float32).scatter_add(-1, ids, positions)
        gate = self.gate(hidden).float().sigmoid() * valid.any(-1, keepdim=True)
        native = base_logits.float().softmax(dim=-1)
        predicted = ((1 - gate) * native + gate * copy).clamp_min(1e-30).log()
        if return_alignment:
            return predicted, positions * gate
        return predicted


class DuplexLM(nn.Module):
    """Predict language tokens and listen/speak/revise actions from the same history."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab, config.width)
        nn.init.normal_(self.tokens.weight, std=0.02)
        self.blocks = nn.ModuleList(DuplexBlock(config) for _ in range(config.depth))
        self.norm = nn.RMSNorm(config.width)
        self.action_head = nn.Linear(config.width, 3 if config.split_stop else config.action_count, bias=False)
        self.stop_head = nn.Linear(config.width, 1) if config.split_stop else None
        self.copy = CopyHead(config.width) if config.copy_window else None
        self.response_context = None
        if config.response_context:
            self.response_context = nn.Sequential(
                nn.Linear(2 * config.width, config.width), nn.SiLU(), nn.Linear(config.width, config.width),
            )
            nn.init.zeros_(self.response_context[-1].weight)
            nn.init.zeros_(self.response_context[-1].bias)
        self.frames = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=4, stride=4), nn.GELU(), nn.Flatten(start_dim=1),
            nn.Linear(24 * 6 * 6, config.width), nn.RMSNorm(config.width),
        )
        self.frame_positions = nn.Parameter(torch.empty(2, config.width)) if config.frame_columns else None
        if self.frame_positions is not None:
            nn.init.normal_(self.frame_positions, std=0.02)
        self.visual_transition = None
        if config.visual_transition:
            self.visual_transition = nn.Sequential(
                nn.Linear(3 * config.width, config.width), nn.SiLU(),
                nn.Linear(config.width, config.width), nn.RMSNorm(config.width),
            )
        self.temporal_video = DuplexVideoEncoder() if config.temporal_video else None
        self.temporal_projection = nn.Linear(128 + 4, config.width, bias=False) if config.temporal_video else None
        self.register_buffer("audio_window", torch.hann_window(256))
        self.audio = nn.Sequential(nn.Linear(16 * 48, config.width), nn.GELU(), nn.RMSNorm(config.width))
        self.near_field = DuplexAcousticEncoder(classes=9) if config.acoustic_context else None
        self.voice_projection = nn.Linear(128 + 9, config.width, bias=False) if self.near_field is not None else None

    def _audio_features(self, waveform):
        windows = waveform.float().reshape(-1, 16, 256) * self.audio_window.float()
        spectrum = torch.fft.rfft(windows, dim=-1).abs()
        bands = torch.cat((spectrum[..., :32], spectrum[..., 32:128].reshape(-1, 16, 16, 6).mean(-1)), dim=-1)
        return torch.log1p(bands).flatten(start_dim=1)

    def voice_embedding(self, waveform):
        features, evidence = self.near_field(waveform)
        return self.voice_projection(torch.cat((features, evidence.log_softmax(-1)), dim=-1))

    def visual_features(self, pixels):
        if pixels.ndim == 4:
            return self.frames(pixels)
        current = self.frames(pixels[:, -1])
        if self.visual_transition is not None:
            previous = self.frames(pixels[:, -2])
            features = torch.cat((current, previous, current - previous), dim=-1)
            current = current + self.visual_transition(features)
        if self.temporal_video is not None:
            features, actions = self.temporal_video(pixels)
            current = current + self.temporal_projection(torch.cat((features, actions.log_softmax(-1)), dim=-1))
        return current

    def encode(self, ids, *, state=None, keep_state=False, frames=None, audio=None, voice=None):
        if ids.ndim != 2 or not 1 <= ids.shape[1] <= self.config.window:
            raise ValueError("expected (batch, tokens) fitting one attention window")
        hidden = self.tokens(ids)
        if frames is not None or audio is not None or voice is not None:
            flat = hidden.flatten(0, 1)
            if frames is not None:
                positions, pixels = frames
                flat = flat.index_add(0, positions, self.visual_features(pixels).to(flat.dtype))
                if self.frame_positions is not None:
                    current = pixels if pixels.ndim == 4 else pixels[:, -1]
                    left, right = current.chunk(2, dim=-1)
                    columns = torch.stack((left, right), dim=1).flatten(0, 1).repeat_interleave(2, dim=-1)
                    features = self.frames(columns).reshape(len(current), 2, -1) + self.frame_positions
                    next_positions = positions[:, None] + torch.arange(1, 3, device=positions.device)
                    flat = flat.index_add(0, next_positions.flatten(), features.flatten(0, 1).to(flat.dtype))
            if audio is not None:
                positions, waveform = audio
                flat = flat.index_add(0, positions, self.audio(self._audio_features(waveform)).to(flat.dtype))
            if voice is not None:
                positions, waveform = voice
                flat = flat.index_add(0, positions, self.voice_embedding(waveform).to(flat.dtype))
            hidden = flat.reshape_as(hidden)
        start = state.position if state is not None else 0
        new_layers = []
        for index, block in enumerate(self.blocks):
            hidden, current = block(
                hidden, start=start, previous=state.layers[index] if state is not None else None, keep_state=keep_state,
            )
            if keep_state:
                new_layers.append(current)
        updated = StreamState(start + ids.shape[1], tuple(new_layers)) if keep_state else None
        return self.norm(hidden), updated

    def response_features(self, hidden, context=None):
        if self.response_context is None or context is None:
            return hidden
        return hidden + self.response_context(torch.cat((hidden, context), dim=-1))

    def logits(self, hidden):
        return F.linear(hidden, self.tokens.weight)

    def forward(self, ids, **options):
        hidden, state = self.encode(ids, **options)
        return self.logits(hidden), self.action_head(hidden), state


def save_checkpoint(path, model, *, tokenizer_sha256, stage, progress, optimizer, rng, settings):
    pending = path.with_suffix(".tmp")
    torch.save({
        "format": getattr(model, "checkpoint_format", CHECKPOINT_FORMAT), "config": asdict(model.config),
        "state_dict": model.state_dict(), "tokenizer_sha256": tokenizer_sha256, "stage": stage,
        "progress": progress, "optimizer": optimizer.state_dict(), "rng": rng.get_state(),
        "settings": json.loads(json.dumps(settings, allow_nan=False)),
    }, pending)
    pending.replace(path)


def load_checkpoint(path, tokenizer_path):
    # Early native runs stored the TorchVersion string subclass in their provenance.
    with torch.serialization.safe_globals([type(torch.__version__)]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format"] == CHECKPOINT_FORMAT:
        model_type, config_type = DuplexLM, DuplexConfig
    elif checkpoint["format"] == STREAM_FORMAT:
        model_type, config_type = StreamModel, StreamConfig
    else:
        raise ValueError("unsupported native PBSLM checkpoint")
    if checkpoint["tokenizer_sha256"] != file_sha256(tokenizer_path):
        raise ValueError("tokenizer checksum does not match the native checkpoint")
    model = model_type(config_type(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model, checkpoint
