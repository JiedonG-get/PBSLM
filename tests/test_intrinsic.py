import unittest
from types import SimpleNamespace

import torch
from torch import nn

from evaluation.intrinsic_metrics import ABSTAIN_ALL, calibrate, fixed_threshold_curve
from evaluation.parallel_speech import AcousticEvents
from models.packed_weights import PackedMatrix, pack_modules
from models.parallel_audio_codec import AudioConfig, SpeechBlockCodec
from models.parallel_stream import StreamConfig, StreamModel
from runtime.duplex_playback import DuplexPlayback
from runtime.parallel_stream import CONTINUE, STOP, InputPorts, StreamRuntime


class PackedWeightsTests(unittest.TestCase):
    def test_odd_width_packing_and_tiled_projection(self):
        torch.manual_seed(222)
        weight = torch.randn(11, 13)
        vector = torch.randn(2, 13)
        matrix = PackedMatrix(11, 13, bits=4, group_size=8, tile_rows=3)
        matrix.pack(weight)
        dense = matrix.lookup(torch.arange(11), torch.float32)
        torch.testing.assert_close(matrix(vector), vector @ dense.T, rtol=1e-5, atol=2e-6)
        self.assertEqual(matrix.codes.shape, (11, 8))
        self.assertLess(float((dense - weight).abs().max()), .25)

    def test_packed_embedding_remains_the_same_output_matrix(self):
        model = StreamModel(StreamConfig(32, width=24, depth=1))
        pack_modules(model, bits=8, group_size=16, tile_rows=7)
        self.assertFalse(any(isinstance(layer, nn.Embedding) for layer in model.modules()))
        ids = torch.arange(32)
        x = model.tokens(ids)
        torch.testing.assert_close(model.token_logits(x), x @ x.T, atol=1e-7, rtol=1e-5)

    def test_calibration_handles_tied_scores_as_one_threshold(self):
        logits = torch.zeros(2, 17)
        logits[:, 0] = 4.
        answers = torch.tensor([0, 1])
        self.assertEqual(calibrate(logits, answers, .25), ABSTAIN_ALL)
        logits[:, 0] = 1000.
        self.assertEqual(fixed_threshold_curve(logits, answers)[-1]["answered"], 0)


class PlaybackTests(unittest.TestCase):
    def test_stop_probe_holds_audio_until_the_current_stop_is_committed(self):
        codec = AcousticEvents(SpeechBlockCodec(AudioConfig(samples=16, spectral_bins=8, code_width=4, width=8)))
        model = StreamModel(StreamConfig(32, width=24, depth=1, port_version=2, audio_bins=codec.width))
        with torch.no_grad():
            model.action.weight.zero_()
            model.action.bias.copy_(torch.tensor([-1., 1., -1., -1., -1.]))
            model.emit.weight.zero_()
            model.emit.bias.copy_(torch.tensor([-1., 1., -1.]))
        playback = DuplexPlayback(StreamRuntime(model), codec)
        self.assertTrue(playback.offer(playback.propose()))
        playing = playback.next_block()
        self.assertIsNotNone(playing)
        self.assertTrue(playback.receive(InputPorts(text=torch.tensor([12])), stop_probe=lambda: True))
        stopped = playback.propose()
        self.assertEqual(stopped.action, STOP)
        self.assertFalse(playback.offer(stopped))
        self.assertIsNone(playback.next_block())
        self.assertTrue(playback.acknowledge(playing.sequence))
        self.assertIsNone(playback.next_block())
        stopped = playback.propose()
        self.assertEqual(stopped.action, STOP)
        self.assertTrue(playback.offer(stopped))
        self.assertIsNone(playback.next_block())
        silent = playback.propose()
        self.assertNotEqual(silent.action, STOP)
        self.assertIsNone(silent.output.audio)
        self.assertTrue(playback.offer(silent))
        self.assertIsNone(playback.next_block())
        playback.receive(InputPorts(text=torch.tensor([23])))
        self.assertIsNotNone(playback.propose().output.audio)

    def test_only_completed_audio_updates_the_delivered_state(self):
        codec = AcousticEvents(SpeechBlockCodec(AudioConfig(samples=16, spectral_bins=8, code_width=4, width=8)))
        model = StreamModel(StreamConfig(32, width=24, depth=1, port_version=2, audio_bins=codec.width))
        with torch.no_grad():
            model.action.weight.zero_()
            model.action.bias.copy_(torch.tensor([-1., 1., -1., -1., -1.]))
            model.emit.weight.zero_()
            model.emit.bias.copy_(torch.tensor([-1., 1., -1.]))
        stream = StreamRuntime(model)
        output = DuplexPlayback(stream, codec)
        stale = output.propose()
        output.receive(InputPorts(text=torch.tensor([12])))
        self.assertFalse(output.offer(stale))
        fresh = output.propose()
        before = stream.state.delivered
        self.assertTrue(output.offer(fresh))
        self.assertIs(stream.state.delivered, before)
        in_flight = output.next_block()
        self.assertIsNotNone(in_flight)
        self.assertIsNone(output.next_block())
        output.receive(InputPorts(text=torch.tensor([11])))
        self.assertIsNone(output.next_block())
        self.assertIs(stream.state.delivered, before)
        self.assertTrue(output.acknowledge(in_flight.sequence))
        self.assertIsNone(output.next_block())
        self.assertFalse(output.acknowledge(in_flight.sequence))
        boundary = codec.width // 8
        features = torch.cat((fresh.output.audio[:, :boundary], output._silence[:, boundary:]), dim=1)
        state = SimpleNamespace(delivered=before, layers=(), perception=None, reasoning=None, microphone=None)
        expected = model.commit_output(state, audio=features).delivered
        torch.testing.assert_close(stream.state.delivered, expected)
        with torch.no_grad():
            model.action.bias[CONTINUE] = 2
        self.assertTrue(output.offer(output.propose()))
        second = output.next_block()
        self.assertIsNotNone(second)
        self.assertTrue(output.acknowledge(second.sequence))
        output.receive(InputPorts(text=torch.tensor([8])))
        with torch.no_grad():
            model.action.bias[STOP] = 3
        self.assertTrue(output.offer(output.propose()))
        self.assertIsNone(output.next_block())
