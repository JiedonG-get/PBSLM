import unittest

import torch

from models.adaptive_memory_codec import BOS, AdaptiveMemoryCodec


class AdaptiveMemoryCodecTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(138)
        self.values = torch.randint(0, BOS, (3, 15))

    @torch.no_grad()
    def test_causal_batch_agrees_with_stream_after_window_rollover(self):
        for use_memory in (True, False):
            model = AdaptiveMemoryCodec(width=16, history=5, use_memory=use_memory).eval()
            state = model.stream()
            previous = torch.full((len(self.values),), BOS, dtype=torch.long)
            predictions = []
            for target in self.values.T:
                predictions.append(state.step(previous))
                previous = target
            torch.testing.assert_close(model(self.values), torch.stack(predictions, dim=1), atol=1e-6, rtol=1e-6)
            self.assertLessEqual(len(state.keys), 5)

    @torch.no_grad()
    def test_prediction_cannot_read_its_own_value(self):
        model = AdaptiveMemoryCodec(width=16, history=5).eval()
        edited = self.values.clone()
        edited[:, 7:] = (edited[:, 7:] + 1) % BOS
        torch.testing.assert_close(model(self.values)[:, :8], model(edited)[:, :8])
