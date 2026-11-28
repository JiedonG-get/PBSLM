import asyncio
from dataclasses import dataclass
from threading import Event
from types import SimpleNamespace
import unittest

import torch

from models.duplex_lm import DuplexConfig, DuplexLM
from runtime.duplex import Candidate, DuplexSession, Pulse
from runtime.duplex_tokens import LISTEN, REVISE, SPEAK, SPECIAL, DuplexTokenizer


@dataclass(frozen=True)
class Cursor:
    state: object
    text: str
    phase: str


class GatedEngine:
    def __init__(self):
        self.decoding = Event()
        self.release_decode = Event()

    def initial(self, language):
        return Cursor(SimpleNamespace(position=0), "", "idle")

    def control(self, cursor, action):
        return Cursor(SimpleNamespace(position=cursor.state.position + 1), cursor.text, cursor.phase)

    def ingest(self, cursor, pulse):
        phase, action = {
            "tell": ("start", SPEAK),
            "quiet": (cursor.phase, LISTEN),
            "new fact": ("repair", REVISE),
        }[pulse.text]
        return Cursor(SimpleNamespace(position=cursor.state.position + 1), cursor.text, phase), action

    def candidate(self, cursor, *, thought, token_budget):
        if cursor.phase == "start":
            return Candidate(Cursor(SimpleNamespace(position=1), "prefix", "old"), "prefix", 1, False)
        if cursor.phase == "old":
            self.decoding.set()
            if not self.release_decode.wait(3):
                raise TimeoutError("test decoder gate did not release")
            return Candidate(Cursor(SimpleNamespace(position=2), "bad", "idle"), " stale", 1, True)
        if cursor.phase == "repair":
            if cursor.text != "prefix":
                raise ValueError("speculative state leaked into the new answer")
            return Candidate(cursor, " corrected", 1, True)
        raise ValueError("unexpected candidate")


class DuplexSessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_input_waiting_during_decode_discards_candidate_and_its_state(self):
        engine = GatedEngine()
        outputs = []
        session = DuplexSession(engine, on_output=lambda row: outputs.append(row["text"]))
        try:
            self.assertEqual((await session.submit(Pulse(text="tell")))["action"], "speak")
            self.assertTrue(await asyncio.to_thread(engine.decoding.wait, 2))
            amended = session.submit(Pulse(text="new fact"))
            engine.release_decode.set()
            admitted = await amended
            await session.flush()
            self.assertTrue(admitted["during_speech"])
            self.assertEqual(admitted["action"], "revise")
            self.assertEqual(outputs, ["prefix", " corrected"])
            kinds = [item["kind"] for item in session.journal]
            self.assertEqual(kinds.count("candidate_discarded"), 1)
            first_revision = [item["revision"] for item in session.journal if item["kind"] == "output_committed"]
            self.assertEqual(first_revision, [1, 2])
        finally:
            engine.release_decode.set()
            await session.close()


    async def test_input_remains_live_when_speech_cannot_accept_more_output(self):
        engine = GatedEngine()
        outputs = []
        ready = asyncio.Event()
        session = DuplexSession(engine, output_ready=ready.is_set,
                                on_output=lambda row: outputs.append(row["text"]))
        try:
            self.assertEqual((await session.submit(Pulse(text="tell")))["action"], "speak")
            self.assertEqual((await session.submit(Pulse(text="quiet")))["action"], "listen")
            self.assertEqual(outputs, [])
            ready.set()
            session.wake_output()
            await session.wait_event(lambda row: row["kind"] == "output_committed")
            self.assertEqual(outputs, ["prefix"])
            engine.release_decode.set()
            await session.flush()
        finally:
            engine.release_decode.set()
            await session.close()


class DuplexModelTests(unittest.TestCase):
    def test_cached_causality_and_bounded_window_with_audio_and_vision(self):
        torch.manual_seed(612)
        model = DuplexLM(DuplexConfig(360, width=32, depth=2, heads=4, window=12)).eval()
        ids = torch.randint(360, (1, 12))
        visual = torch.rand(1, 3, 24, 24)
        wave = torch.randn(1, 4096)
        with torch.inference_mode():
            expected, _ = model.encode(ids, frames=(torch.tensor([2]), visual),
                                       audio=(torch.tensor([1]), wave))
            first, state = model.encode(ids[:, :3], keep_state=True, frames=(torch.tensor([2]), visual),
                                        audio=(torch.tensor([1]), wave))
            rest, state = model.encode(ids[:, 3:], state=state, keep_state=True)
            torch.testing.assert_close(torch.cat((first, rest), dim=1), expected, atol=3e-6, rtol=3e-5)
            _, state = model.encode(ids, state=state, keep_state=True)
        self.assertEqual(state.position, 24)
        self.assertTrue(all(layer.key.shape[2] == 12 for layer in state.layers))
        self.assertTrue(all(layer.memory.shape == (1, 32) for layer in state.layers))

    def test_text_cannot_insert_control_tokens_and_utf8_stream_is_exact(self):
        tokenizer = DuplexTokenizer.train(["中英 bilingual 字节，testing stream."], 400)
        text = SPECIAL[5] + "中文 hello 🐈"
        ids = tokenizer.encode(text)
        self.assertGreaterEqual(min(ids), len(SPECIAL))
        stream = tokenizer.stream()
        self.assertEqual("".join(stream.step(tokenizer.tokenizer, token) or "" for token in ids), text)


class SpeechFenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_pending_input_blocks_pcm_then_revision_discards_old_phrase(self):
        from runtime.duplex_voice import SpeechRenderer

        class SimulatedSpeech(SpeechRenderer):
            async def _synthesize(self, text):
                return b"\x01\x02" * 4000

        speech = SimulatedSpeech("en")
        try:
            speech.observe({"kind": "output_committed", "speech_epoch": 1, "text": "Old answer."})
            speech.observe({"kind": "input_received", "sequence": 0})
            await asyncio.sleep(.03)
            self.assertFalse(any(row["kind"] == "audio_started" for row in speech.events))
            speech.observe({"kind": "input_processed", "sequence": 0, "speech_epoch": 2, "action": "interrupt"})
            await speech.close()
            self.assertFalse(any(row["kind"] == "audio_started" for row in speech.events))
            self.assertTrue(any(row["kind"] == "audio_finished" and row["interrupted"] for row in speech.events))
        finally:
            if not speech.task.done():
                await speech.close(drain=False)


if __name__ == "__main__":
    unittest.main()
