import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from evaluation.duplex_growth_isolation import freeze_backbone_train_new_slices, old_weight_differences
from models.duplex_growth import widen_feed_forward
from models.duplex_lm import DuplexConfig, DuplexLM, file_sha256, load_checkpoint, save_checkpoint


class DuplexGrowthTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.model = DuplexLM(DuplexConfig(vocab=48, width=16, depth=2, heads=2, window=12))
        self.tokens = torch.randint(0, self.model.config.vocab, (2, 7))

    def test_expansion_preserves_chunked_token_outputs_and_recurrent_state(self):
        self.model.eval()
        first_before, state_before = self.model.encode(self.tokens[:, :4], keep_state=True)
        second_before, final_before = self.model.encode(
            self.tokens[:, 4:], state=state_before, keep_state=True,
        )
        logits_before = self.model.logits(torch.cat((first_before, second_before), dim=1))

        widen_feed_forward(self.model, 5)
        widen_feed_forward(self.model, 3)
        first_after, state_after = self.model.encode(self.tokens[:, :4], keep_state=True)
        second_after, final_after = self.model.encode(
            self.tokens[:, 4:], state=state_after, keep_state=True,
        )
        logits_after = self.model.logits(torch.cat((first_after, second_after), dim=1))

        torch.testing.assert_close(logits_after, logits_before, rtol=0, atol=1e-6)
        self.assertEqual(final_after.position, final_before.position)
        for actual, expected in zip(final_after.layers, final_before.layers, strict=True):
            torch.testing.assert_close(actual.key, expected.key, rtol=0, atol=1e-6)
            torch.testing.assert_close(actual.value, expected.value, rtol=0, atol=1e-6)
            torch.testing.assert_close(actual.memory, expected.memory, rtol=0, atol=1e-6)
        self.assertEqual(self.model.config.ffn_width, 4 * self.model.config.width + 8)

    def test_added_units_receive_gradients_after_zero_output_initialization(self):
        widen_feed_forward(self.model, 4)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        targets = torch.randint(0, self.model.config.vocab, self.tokens.shape)

        hidden, _ = self.model.encode(self.tokens)
        first_loss = F.cross_entropy(self.model.logits(hidden).flatten(0, 1), targets.flatten())
        first_loss.backward()
        first_block = self.model.blocks[0]
        self.assertEqual(torch.count_nonzero(first_block.up.weight.grad[-4:]).item(), 0)
        self.assertGreater(torch.count_nonzero(first_block.down.weight.grad[:, -4:]).item(), 0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        hidden, _ = self.model.encode(self.tokens)
        second_loss = F.cross_entropy(self.model.logits(hidden).flatten(0, 1), targets.flatten())
        second_loss.backward()
        self.assertGreater(torch.count_nonzero(first_block.up.weight.grad[-4:]).item(), 0)

    def test_expanded_checkpoint_reloads_with_its_growth_config(self):
        widen_feed_forward(self.model, 6)
        optimizer = torch.optim.AdamW(self.model.parameters())
        rng = torch.Generator().manual_seed(41)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = root / "tokenizer.json"
            tokenizer.write_text("test tokenizer", encoding="utf-8")
            checkpoint = root / "grown.pt"
            save_checkpoint(checkpoint, self.model, tokenizer_sha256=file_sha256(tokenizer),
                            stage="test", progress={"step": 1}, optimizer=optimizer,
                            rng=rng, settings={})
            restored, _ = load_checkpoint(checkpoint, tokenizer)

        self.assertEqual(restored.config.ffn_width, 4 * restored.config.width + 6)
        with torch.inference_mode():
            expected, _ = self.model.encode(self.tokens)
            actual, _ = restored.encode(self.tokens)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_new_weight_only_updates_leave_the_original_backbone_unchanged(self):
        original = {name: value.detach().clone() for name, value in self.model.named_parameters()}
        hooks, old_width = freeze_backbone_train_new_slices(self.model, 4)
        optimizer = torch.optim.AdamW(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad],
            lr=0.01, weight_decay=0.0,
        )
        targets = torch.randint(0, self.model.config.vocab, self.tokens.shape)
        new_up_before = [block.up.weight.detach()[-4:].clone() for block in self.model.blocks]
        new_down_before = [block.down.weight.detach()[:, -4:].clone() for block in self.model.blocks]

        for _ in range(4):
            hidden, _ = self.model.encode(self.tokens)
            loss = F.cross_entropy(self.model.logits(hidden).flatten(0, 1), targets.flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        self.assertEqual(old_width, 4 * self.model.config.width)
        self.assertEqual(old_weight_differences(self.model, original, old_width), [])
        self.assertTrue(any(not torch.equal(block.up.weight.detach()[-4:], before)
                            for block, before in zip(self.model.blocks, new_up_before, strict=True)))
        self.assertTrue(any(not torch.equal(block.down.weight.detach()[:, -4:], before)
                            for block, before in zip(self.model.blocks, new_down_before, strict=True)))
        for hook in hooks:
            hook.remove()


if __name__ == "__main__":
    unittest.main()
