"""Build duplex episodes from speaker-disjoint waveforms and changing images."""

from dataclasses import dataclass
import torch
from torch.nn import functional as F

from evaluation.duplex_speech import speech_scenes
from evaluation.parallel_stream_fixtures import PortBatch
from models.parallel_audio_codec import AudioConfig, FORMAT, SpeechBlockCodec, inverse_levels, quantize
from runtime.parallel_stream import CONTINUE, LISTEN, SPEAK, STOP


FRAMES_PER_EVENT = 8
VOICE_EVENTS = 6
VOICE_START = 1
STOP_EVENT = VOICE_START + VOICE_EVENTS - 1
CLASSES = ("left", "right", "stop", "yes")
OUTPUT_WORDS = ("left", "right")


def load_codec(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT:
        raise ValueError("expected a parallel speech codec checkpoint")
    codec = SpeechBlockCodec(AudioConfig(**payload["config"]))
    codec.load_state_dict(payload["model"])
    return codec.to(device).eval()


@dataclass
class AcousticEvents:
    """Code 160 ms input events with no dependency on subsequent audio."""

    codec: SpeechBlockCodec

    @property
    def samples(self):
        return self.codec.config.samples * FRAMES_PER_EVENT

    @property
    def width(self):
        return (self.codec.config.code_width + 1) * FRAMES_PER_EVENT

    @torch.inference_mode()
    def encode(self, wave):
        shape = wave.shape[:-1]
        groups = wave.reshape(-1, FRAMES_PER_EVENT, self.codec.config.samples)
        codes, gains = self.codec.encode(groups)
        features = inverse_levels(codes, self.codec.config.levels)
        return torch.cat((features, inverse_levels(gains, 256)), dim=-1).reshape(*shape, self.width)

    @torch.inference_mode()
    def decode(self, features):
        shape = features.shape[:-1]
        code_width = self.codec.config.code_width
        chunks = features.reshape(-1, FRAMES_PER_EVENT, code_width + 1).clamp(-1, 1)
        codes, _ = quantize(chunks[..., :code_width], self.codec.config.levels)
        gains, _ = quantize(chunks[..., code_width:], 256)
        return self.codec.decode(codes, gains).reshape(*shape, self.samples)

    def events(self, wave):
        length = self.samples * VOICE_EVENTS
        return wave[..., :length].reshape(*wave.shape[:-1], VOICE_EVENTS, self.samples)


@torch.inference_mode()
def voice_examples(source, codec, split, count, *, include_waveforms=False):
    voices = {name: [] for name in CLASSES}
    identities = {name: [] for name in CLASSES}
    for scene in speech_scenes(source, split, count):
        name = scene.kind.removeprefix("speech_")
        if name in voices:
            voices[name].append(torch.cat([step.event.audio for step in scene.steps[1:]]))
            identities[name].append(scene.identity)
    device = codec.codec.basis.device
    waveform_bank = {name: torch.stack(waves) for name, waves in voices.items()}
    coded = {name: codec.encode(codec.events(waves.to(device))).cpu() for name, waves in waveform_bank.items()}
    if include_waveforms:
        return coded, identities, waveform_bank
    return coded, identities


def episodes(voices, narrator, generator, batch, image_side, symbols, *, held_out=False, clip_indices=None):
    """An alert can begin before a new spoken stop request has been heard."""
    ticks = VOICE_EVENTS + VOICE_START + 2
    voice = torch.zeros(ticks, batch, narrator.size(-1))
    background = torch.zeros_like(voice)
    output_audio = torch.zeros_like(voice)
    vision = torch.zeros(ticks, batch, 3, image_side, image_side)
    output_vision = torch.zeros_like(vision)
    text = torch.zeros(ticks, batch, dtype=torch.long)
    actions = torch.full_like(text, LISTEN)
    output_text = torch.zeros_like(text)
    present = torch.zeros(ticks, batch, 4, dtype=torch.bool)
    emit = torch.zeros(ticks, batch, 3, dtype=torch.bool)
    think = torch.zeros(ticks, batch, dtype=torch.bool)
    side = torch.randint(2, (batch,), generator=generator)
    command = torch.randint(len(CLASSES), (batch,), generator=generator)
    halt = command == CLASSES.index("stop")
    active = torch.rand(batch, generator=generator) >= .2
    novel = torch.randint(image_side // 2, (batch,), generator=generator)
    request_symbol, quiet_symbol, *spoken_symbols = symbols
    text[0] = torch.where(active, request_symbol, quiet_symbol)
    present[0, :, 0] = True
    for index, word in enumerate(CLASSES):
        selected = command == index
        examples = torch.randint(len(voices[word]), (batch,), generator=generator)
        voice[VOICE_START:VOICE_START + VOICE_EVENTS, selected] = voices[word][examples[selected]].transpose(0, 1)
        if clip_indices is not None:
            clip_indices[selected] = examples[selected]
    present[VOICE_START:VOICE_START + VOICE_EVENTS, :, 3] = True
    left = torch.arange(image_side)[None, None, :] < image_side // 2
    y = torch.arange(image_side)[None, :, None]
    x = torch.arange(image_side)[None, None, :]
    for tick in range(ticks):
        # Location membership stays fixed while the object moves within each half.
        inside = (left == (side == 0)[:, None, None])
        inside = inside & ((x % (image_side // 2) - image_side // 4).abs() <= 2)
        center = (novel + tick * (3 if held_out else 1)) % (image_side - 5) + 2
        inside = inside & ((y - center[:, None, None]).abs() <= 2)
        vision[tick, :, 1] = inside.to(torch.float32) * .85
        present[tick, :, 2] = True
        output_vision[tick] = vision[tick]
    # One text token conveys the selected side and audio continues independently.
    output_text[0] = torch.tensor(spoken_symbols)[side]
    actions[0] = torch.where(active, SPEAK, LISTEN)
    for tick in range(VOICE_START, STOP_EVENT + 1):
        playing = active & ~halt if tick == STOP_EVENT else active
        actions[tick] = torch.where(playing, CONTINUE, LISTEN)
        emit[tick, :, 1] = playing
        think[tick] = active
        output_audio[tick] = narrator[side, tick - VOICE_START]
    actions[STOP_EVENT] = torch.where(active & halt, STOP, actions[STOP_EVENT])
    present[VOICE_START:STOP_EVENT + 1, :, 1] = True
    background[VOICE_START:STOP_EVENT + 1] = .01 * torch.randn(
        background[VOICE_START:STOP_EVENT + 1].shape, generator=generator,
    )
    emit[0, :, 0] = active
    emit[0, :, 2] = active
    # Inputs are waveform code events. Between events the stationary clock is explicit.
    elapsed = torch.ones(ticks, batch, 1)
    return PortBatch(text, background, vision, voice, present, elapsed, actions, think,
                     emit, output_text, output_audio, output_vision), side, command, active


@torch.inference_mode()
def canonical_outputs(voices):
    # Select fixed clips from training data without inspecting the held-out outputs.
    return torch.stack([voices[word][0] for word in OUTPUT_WORDS])


def normalized_similarity(output, reference):
    return F.cosine_similarity(output.flatten(1), reference.flatten(1), dim=-1)
