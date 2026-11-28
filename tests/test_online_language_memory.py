import unittest

import torch

from models.online_language_memory import OnlineLanguageMemory
from models.parallel_stream import StreamConfig, StreamModel


class OnlineLanguageMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(671)
        self.model = OnlineLanguageMemory(StreamModel(StreamConfig(48, width=24, depth=2)), key_width=8, value_width=8).eval()

    def test_future_tokens_cannot_change_earlier_predictions(self):
        tokens = torch.randint(48, (3, 19))
        changed = tokens.clone()
        changed[:, 11:] = (changed[:, 11:] + 3) % 48
        with torch.inference_mode():
            first, _ = self.model(tokens)
            second, _ = self.model(changed)
        torch.testing.assert_close(first[:, :11], second[:, :11], rtol=0, atol=0)

    def test_incremental_execution_matches_batch_and_off_control(self):
        tokens = torch.randint(48, (2, 37))
        with torch.inference_mode():
            expected, state = self.model(tokens)
            chunks, streaming = [], None
            for chunk in tokens.split(7, dim=1):
                logits, streaming = self.model(chunk, streaming)
                chunks.append(logits)
            actual, _ = self.model(tokens, mode="off")
            baseline, _ = self.model.backbone.language(tokens)
        torch.testing.assert_close(torch.cat(chunks, 1), expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(streaming.weights, state.weights, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)

    def test_memory_read_and_write_receive_gradients_with_frozen_backbone(self):
        tokens = torch.randint(48, (2, 17))
        prediction, _ = self.model(tokens)
        prediction.square().mean().backward()
        for layer in (self.model.key, self.model.value, self.model.read, self.model.update_rate, self.model.read_rate):
            self.assertTrue(any(parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
                                for parameter in layer.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in self.model.backbone.parameters()))


if __name__ == "__main__":
    unittest.main()
