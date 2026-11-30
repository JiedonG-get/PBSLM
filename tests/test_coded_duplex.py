from pathlib import Path
import tempfile
import unittest

import numpy as np

from models.address_reader import Address
from models.program_memory import ProgramMemory, write_memory
from runtime.coded_duplex import CodedDuplexEngine
from runtime.coded_memory import CodedMemory, open_session, slot_for
from runtime.duplex import DuplexSession, Pulse
from runtime.online_learning import Feedback
from runtime.duplex_tokens import INTERRUPT, RESUME


class Reader:
    def eval(self):
        return self

    def read(self, texts):
        return [Address(int(text), 3, 0, 1.) for text in texts]


class CodedDuplexTests(unittest.IsolatedAsyncioTestCase):
    async def test_committed_feedback_revises_the_current_answer_and_audio_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            write_memory(folder / "base.cdm", np.array([[4, 9]], dtype=np.uint8), np.array([3], dtype=np.uint8))
            with ProgramMemory(folder / "base.cdm") as memory:
                adapter = CodedMemory(Reader(), memory, "a" * 64)
                ledger = open_session(adapter, folder / "feedback.sqlite3")
                engine = CodedDuplexEngine(ledger)
                session = DuplexSession(engine, ledger=ledger, output_interval=.01,
                                        think_every=2, on_event=engine.observe_event)
                try:
                    await session.submit(Pulse(text="0"))
                    await session.wait_event(lambda event: event["kind"] == "output_committed")
                    first_epoch = session._speech_epoch
                    update = Feedback("change", slot_for(0, 3, 0), "0", "7", "test")
                    receipt = await session.feedback(update)
                    self.assertEqual(receipt["speech_epoch"], first_epoch + 1)
                    self.assertEqual(receipt["action"], "revise")
                    await session.flush()
                    output = "".join(event["text"] for event in session.journal
                                     if event["kind"] == "output_committed" and event["speech_epoch"] == first_epoch + 1)
                    self.assertIn("7.", output)
                    self.assertNotIn("4.", output)
                    self.assertEqual(engine.delivered_samples, 0)
                    engine.acknowledge_audio({"kind": "audio_block_completed", "samples": 441, "epoch": first_epoch + 1})
                    self.assertEqual(engine.delivered_samples, 441)
                    engine.acknowledge_audio({"kind": "audio_finished", "epoch": first_epoch + 1,
                                              "phrase": "7.", "interrupted": False})
                    self.assertEqual(engine.trace[-1]["value"], 7)
                    planned = engine._plan(session._cursor, "0")
                    engine.observe_event({"kind": "input_processed", "action": "speak", "speech_epoch": 10})
                    engine.acknowledge_audio({"kind": "audio_finished", "epoch": 10,
                                              "phrase": "The recorded", "interrupted": False})
                    paused = engine.control(planned, INTERRUPT)
                    resumed = engine.control(paused, RESUME)
                    self.assertEqual(resumed.offset, 2)
                    engine.observe_event({"kind": "input_processed", "action": "resume", "speech_epoch": 11})
                    engine.acknowledge_audio({"kind": "audio_finished", "epoch": 11,
                                              "phrase": "code is", "interrupted": False})
                    again = engine.control(engine.control(resumed, INTERRUPT), RESUME)
                    self.assertEqual(again.offset, 4)
                finally:
                    await session.close()
                    ledger.close()


if __name__ == "__main__":
    unittest.main()
