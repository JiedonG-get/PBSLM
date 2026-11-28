"""Counterfactual native-stream episodes with separate sources and destinations."""

from dataclasses import dataclass

import torch

from runtime.parallel_stream import CONTINUE, LISTEN, REVISE, SPEAK, STOP


@dataclass(frozen=True)
class PortBatch:
    text: torch.Tensor
    background: torch.Tensor
    vision: torch.Tensor
    voice: torch.Tensor
    present: torch.Tensor
    elapsed: torch.Tensor
    action: torch.Tensor
    think: torch.Tensor
    output_present: torch.Tensor
    output_text: torch.Tensor
    output_audio: torch.Tensor
    output_vision: torch.Tensor

    def to(self, device):
        return PortBatch(*(tensor.to(device) for tensor in vars(self).values()))


def vocabulary(tokenizer):
    # Independently generated episodes use atomic, readable symbols.
    surfaces = {
        "signal": " start", "quiet": " no", "resume": " state",
        "red": "红", "white": "白", "blue": "蓝", "yellow": "黄",
        "garden": "A", "desert": "B", "forest": "C", "mountain": "D",
        "river": "E", "island": "F", "bridge": "G", "cloud": "H",
        "copper": "1", "silver": "2", "gold": "3", "stone": "4",
        "map": "?", "key": "=", "unknown": "0",
    }
    table = {}
    for word, surface in surfaces.items():
        ids = tokenizer.encode(surface)
        if len(ids) != 1:
            raise ValueError(f"expected a single token for {surface!r}, got {ids}")
        table[word] = ids[0]
    return table


def episodes(config, words, batch, generator, *, held_out=False, counterfactual=None):
    """Produce the same law with different jitter, screen geometry and input combinations."""
    time = 7
    text = torch.zeros((time, batch), dtype=torch.long)
    size = config.image_side
    bins = config.audio_bins
    background = torch.zeros((time, batch, bins))
    vision = torch.zeros((time, batch, 3, size, size))
    voice = torch.zeros_like(background)
    present = torch.zeros((time, batch, 4), dtype=torch.bool)
    elapsed = torch.ones((time, batch, 1))
    action = torch.full((time, batch), LISTEN, dtype=torch.long)
    think = torch.zeros((time, batch), dtype=torch.bool)
    output_present = torch.zeros((time, batch, 3), dtype=torch.bool)
    output_text = torch.zeros_like(text)
    output_audio = torch.zeros_like(voice)
    output_vision = torch.zeros_like(vision)
    rows = torch.arange(batch)

    colors = torch.randint(4, (batch,), generator=generator)
    replacement = (colors + torch.randint(1, 4, (batch,), generator=generator)) % 4
    field = torch.randint(0, 2, (batch,), generator=generator)
    noise_code = torch.randint(0, 2, (batch,), generator=generator)
    # Labels for stop and continue reuse the same images and background sounds.
    interrupts = torch.rand(batch, generator=generator) < .5
    if counterfactual == "voice":
        interrupts = ~interrupts
    palette = torch.tensor([[.8, .22, .22], [.8, .8, .8], [.2, .35, .8], [.85, .8, .2]])
    color_ids = torch.tensor([words[word] for word in ("red", "white", "blue", "yellow")])
    request = torch.rand(batch, generator=generator) < .85
    if counterfactual == "vision":
        replacement = (replacement + 1) % 4
    if counterfactual == "text":
        request = ~request
    if counterfactual == "audio":
        noise_code = 1 - noise_code

    def patch(destination, shades, step, *, shift):
        side = size // 2
        for sample, shade in enumerate(shades):
            if held_out:
                top = (sample * 3 + shift + 1) % (size - side + 1)
                left = (sample * 7 + shift * 2 + 2) % (size - side + 1)
            else:
                top = (sample + shift) % (size - side + 1)
                left = (sample * 3 + shift) % (size - side + 1)
            destination[step, sample, :, top:top + side, left:left + side] = palette[shade, :, None, None]

    def observe_colors(t, labels, shift):
        present[t, :, 2] = True
        patch(vision, labels, t, shift=shift)

    def request_at(t, decision, objects, *, permitted):
        action[t] = torch.where(permitted, decision, LISTEN)
        output_present[t] = permitted[:, None]
        output_text[t] = color_ids[objects]
        tone = objects if t == 2 else objects + field * 4 + noise_code * 8
        output_audio[t, rows, 2 + tone] = .65
        patch(output_vision, objects, t, shift=0)

    # Noise, frames and voice arrive at the same transaction boundary.
    present[0, :, 0] = True
    text[0] = torch.where(request, words["signal"], words["quiet"])
    observe_colors(1, colors, 1)
    elapsed[1] = .65 if held_out else 1.
    think[1] = request
    request_at(2, SPEAK, colors, permitted=request)
    observe_colors(3, colors, 2)
    present[3, :, 1] = True
    background[3, rows, 3 + noise_code] = .65
    present[3, :, 3] = True
    voice[3, rows, 7 + field] = .65
    think[3] = request
    request_at(3, CONTINUE, colors, permitted=request)
    observe_colors(4, replacement, 3)
    present[4, :, 1] = True
    background[4, rows, 3 + noise_code] = .58
    present[4, :, 3] = True
    voice[4, rows, 11 + interrupts.long()] = .72
    think[4] = request
    request_at(4, REVISE, replacement, permitted=request & ~interrupts)
    action[4] = torch.where(request & interrupts, STOP, action[4])
    present[5, :, 0] = True
    text[5] = words["resume"]
    think[5] = request
    request_at(6, CONTINUE, replacement, permitted=request)
    if held_out:
        elapsed[3:5] = .8
    noise = .025 if held_out else .012
    background.add_(noise * torch.randn(background.shape, generator=generator))
    voice.add_(noise * torch.randn(voice.shape, generator=generator))
    vision.add_(noise * torch.rand(vision.shape, generator=generator)).clamp_(0, 1)
    return PortBatch(text, background, vision, voice, present, elapsed, action, think,
                     output_present, output_text, output_audio, output_vision)
