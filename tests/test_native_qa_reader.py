import tempfile
from pathlib import Path
import unittest

import torch

from models.native_qa_reader import FORMAT, NativeQAReader, load_native_reader
from models.parallel_stream import StreamConfig, StreamModel
from evaluation.native_qa_teacher_targets import project
from training.train_native_qa_reader import span_loss, teacher_loss


class NativeReaderTests(unittest.TestCase):
    def test_teacher_endpoints_align_by_character_and_require_label_agreement(self):
        opening = torch.tensor([-3., -4., 8., -3.])
        closing = torch.tensor([-3., -4., -3., 8.])
        positions, probabilities = project(
            (opening, closing), [None, 0, 1, 1], [(0, 0), (0, 1), (0, 2), (2, 4)],
            [(-1, -1), (0, 4)], "Anna", (1, 1), 2,
        )
        self.assertEqual(positions[:, 0].tolist(), [1, 1])
        logits = torch.zeros(1, 2, 2, requires_grad=True)
        loss = teacher_loss(logits, torch.from_numpy(positions)[None].long(),
                            torch.from_numpy(probabilities)[None])
        loss.backward()
        self.assertTrue(torch.all(logits.grad[0, 1] < 0))
        self.assertIsNone(project((opening, closing), [None, 0, 1, 1], [(0, 0), (0, 1), (0, 2), (2, 4)],
                                  [(-1, -1), (0, 4)], "Anna", (0, 0), 2))

    def test_shared_reverse_does_not_treat_padding_as_observed_context(self):
        torch.manual_seed(8122)
        backbone = StreamModel(StreamConfig(64, width=24, depth=2))
        model = NativeQAReader(backbone, reader_width=12, shared_reverse=True).eval()
        short = torch.randint(64, (1, 9))
        padded = torch.cat((short, torch.randint(64, (1, 7))), dim=1)
        with torch.inference_mode():
            expected = model(short, torch.tensor([9]))
            actual = model(padded, torch.tensor([9]))
        torch.testing.assert_close(actual[:, :9], expected, atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.all(actual[:, 9:] == -1e4))

    def test_margin_uses_only_real_context_spans_when_training_abstention(self):
        logits = torch.tensor([[[-2., -2.], [4., 4.], [-3., -3.], [10., 10.]]], requires_grad=True)
        lengths, null, questions = torch.tensor([3]), torch.tensor([0]), torch.tensor([2])
        margin = span_loss(logits, lengths, null, null, questions, 1.) - span_loss(
            logits, lengths, null, null, questions, 0.,
        )
        self.assertAlmostEqual(float(margin), float(torch.nn.functional.softplus(torch.tensor(0.))), places=5)
        margin.backward()
        self.assertTrue(torch.equal(logits.grad[0, 1], torch.zeros(2)))
        self.assertTrue(torch.equal(logits.grad[0, 3], torch.zeros(2)))
        self.assertTrue(torch.all(logits.grad[0, 0] < 0))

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
