import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluation.parallel_stream_audio import CosineBasis
from models.parallel_stream import StreamConfig, StreamModel
from runtime.online_learning import Feedback
from runtime.parallel_feedback import StreamFeedback
from runtime.parallel_stream import InputPorts, OnlineParameters, StreamRuntime, delta_write


class ParallelStreamTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(181)
        self.model = StreamModel(StreamConfig(48, width=24, depth=2, port_version=2))

    def test_parallel_scan_agrees_with_incremental_state(self):
        tokens = torch.randint(48, (2, 83))
        with torch.inference_mode():
            expected, terminal = self.model.language(tokens)
            actual, state = [], ()
            for piece in tokens.split(11, dim=1):
                logits, state = self.model.language(piece, state)
                actual.append(logits)
        torch.testing.assert_close(torch.cat(actual, dim=1), expected, atol=2e-6, rtol=1e-4)
        for single, batch in zip(state, terminal, strict=True):
            torch.testing.assert_close(single, batch, atol=2e-6, rtol=2e-5)
            self.assertLessEqual(float(single.abs().max()), 1.0)

    def test_new_input_can_arrive_while_a_candidate_is_computing(self):
        runtime = StreamRuntime(self.model)
        original = self.model.project
        started = threading.Event()
        arrived = threading.Event()

        def project(*args, **kwargs):
            started.set()
            if not arrived.wait(2):
                raise TimeoutError("input did not reach the running computation")
            return original(*args, **kwargs)

        self.model.project = project
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(runtime.propose)
            self.assertTrue(started.wait(2))
            try:
                runtime.receive(InputPorts(text=torch.tensor([11])))
            finally:
                arrived.set()
            proposal = pending.result(timeout=2)
        self.assertFalse(runtime.commit(proposal))
        self.model.project = original
        current = runtime.propose()
        self.assertTrue(runtime.commit(current))
        self.assertFalse(runtime.commit(current))

    def test_delta_gradient_changes_correlated_reads_and_revocation_is_exact(self):
        q = torch.tensor([1., 0.])
        neighbor = torch.tensor([.6, .8])
        orthogonal = torch.tensor([0., 1.])
        weights = torch.zeros(2, 2)
        value = torch.tensor([.3, -.7])
        changed = delta_write(weights, q, value, .5)
        torch.testing.assert_close(changed @ neighbor, .3 * value)
        torch.testing.assert_close(changed @ orthogonal, torch.zeros(2))
        memory = OnlineParameters(self.model, capacity=2)
        k, v = torch.randn(2, self.model.config.memory_width)
        memory.write("origin", k, v, .5)
        checkpoint = memory.weights.clone()
        memory.write("correction", k, -v, 1.)
        self.assertFalse(torch.equal(memory.weights, checkpoint))
        memory.revoke("correction")
        self.assertTrue(torch.equal(memory.weights, checkpoint))

    def test_internal_update_preserves_new_input_arriving_during_computation(self):
        runtime = StreamRuntime(self.model)
        started, arrived = threading.Event(), threading.Event()
        original = self.model.deliberate
        with torch.no_grad():
            self.model.do_think.weight.zero_()
            self.model.do_think.bias.fill_(1.)

        def deliberate(state, memory):
            started.set()
            if not arrived.wait(2):
                raise TimeoutError("did not receive input while computing")
            return original(state, memory)

        self.model.deliberate = deliberate
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(runtime.compute)
            self.assertTrue(started.wait(2))
            try:
                runtime.receive(InputPorts(text=torch.tensor([11])))
                after_receive = runtime.state
            finally:
                arrived.set()
            self.assertTrue(pending.result(timeout=2))
        self.assertIs(runtime.state.perception, after_receive.perception)
        self.assertIs(runtime.state.delivered, after_receive.delivered)
        self.assertIsNot(runtime.state.reasoning, after_receive.reasoning)

    def test_output_commit_preserves_new_independent_reasoning(self):
        runtime = StreamRuntime(self.model)
        with torch.no_grad():
            self.model.do_think.weight.zero_()
            self.model.do_think.bias.fill_(1.)
        before = runtime.propose()
        self.assertTrue(runtime.compute())
        reasoning = runtime.state.reasoning
        self.assertTrue(runtime.commit(before))
        self.assertIs(runtime.state.reasoning, reasoning)
        self.assertEqual(runtime.thoughts, 1)

    def test_certified_memory_survives_reopening_and_revocation(self):
        class Tokenizer:
            def encode(self, text):
                return [int(item) for item in text.split()]

        with TemporaryDirectory() as folder:
            path = Path(folder) / "experiences.db"
            adapter = StreamFeedback(self.model, Tokenizer(), "1" * 64)
            with self.subTest("updates"):
                session = StreamRuntime(self.model, feedback_adapter=adapter, database=path)
                try:
                    session.apply_feedback(Feedback("first", "item", "5 12", "9", "test source"))
                    original = adapter.checkpoint()
                    session.apply_feedback(Feedback("second", "item", "5 12", "10", "test source"))
                    self.assertNotEqual(adapter.checkpoint(), original)
                finally:
                    session.close()
            restored = StreamFeedback(self.model, Tokenizer(), "1" * 64)
            session = StreamRuntime(self.model, feedback_adapter=restored, database=path)
            try:
                self.assertEqual(restored.checkpoint(), adapter.checkpoint())
                self.assertEqual(len(session.audit_feedback()), 2)
                session.revoke_feedback("undo", target_id="second", source="test source")
                self.assertEqual(restored.checkpoint(), original)
            finally:
                session.close()

    def test_port_audio_emits_a_real_waveform(self):
        basis = CosineBasis()
        source = torch.zeros(32)
        source[9] = .7
        pcm = basis.decode(source)
        self.assertEqual(tuple(pcm.shape), (256,))
        torch.testing.assert_close(basis.encode(pcm), source, atol=3e-7, rtol=1e-5)
