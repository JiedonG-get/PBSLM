"""A learned stop detector trained on the partial windows used during live playback."""

import torch
from torch import nn

from models.duplex_acoustic import DuplexAcousticEncoder


FORMAT = "pbslm.streaming_stop.v1"


class StreamingStop(nn.Module):
    def __init__(self):
        super().__init__()
        self.acoustic = DuplexAcousticEncoder(classes=9)
        self.stop = nn.Linear(128, 1)
        nn.init.constant_(self.stop.bias, -2.)

    def forward(self, samples):
        features, _ = self.acoustic(samples)
        return features, self.stop(features)


def load_stop(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT:
        raise ValueError("unsupported streaming stop checkpoint")
    model = StreamingStop().to(device).eval()
    model.load_state_dict(payload["model"])
    return model, payload
