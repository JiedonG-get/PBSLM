import tempfile
from pathlib import Path
import unittest

import torch

from models.native_qa_reader import FORMAT, NativeQAReader, load_native_reader
from models.parallel_stream import StreamConfig, StreamModel


class NativeReaderTests(unittest.TestCase):
    def test_question_attention_has_gradients_and_requires_prefix_lengths(self):
        torch.manual_seed(7173)
        model = NativeQAReader(StreamModel(StreamConfig(64, width=24, depth=2)), reader_width=12, query_attention=True)
        tokens = torch.randint(64, (2, 49))
        lengths = torch.tensor([49, 37])
        with self.assertRaises(ValueError):
            model(tokens, lengths)
        output = model(tokens, lengths, torch.tensor([11, 13]))
        self.assertEqual(output.shape, (2, 49, 2))
        self.assertTrue(torch.all(output[1, 37:] == -1e4))
        output[:, :30].square().mean().backward()
        self.assertGreater(float(model.question_read.in_proj_weight.grad.abs().sum()), 0.)

    def test_original_reader_checkpoint_remains_compatible(self):
        model = NativeQAReader(StreamModel(StreamConfig(64, width=24, depth=2)), reader_width=12)
        from dataclasses import asdict

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reader.pt"
            torch.save({"format": FORMAT, "config": asdict(model.backbone.config),
                        "reader_width": 12, "model": model.state_dict()}, path)
            restored, _ = load_native_reader(path)
            self.assertFalse(restored.query_attention)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[key]))


if __name__ == "__main__":
    unittest.main()
