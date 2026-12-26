"""离线检查窗口与掩码，CUDA 环境对照模型的逐段结果。"""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import pyannote_cuda as fast
import qwen_asr as q

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


class Windows(unittest.TestCase):
    def test_turn_budget_and_indices(self):
        spans = {8: 100, 7: 31, 4: 31, 6: 31, 0: 1}
        self.assertEqual(fast.turn_batches(spans, 1), [[8], [7, 4], [6, 0]])
        self.assertEqual(fast.turn_batches({}, 1), [])
        self.assertEqual(list(map(len, fast.turn_batches(dict.fromkeys(range(35), 1), 1))), [16, 16, 3])

    def test_masks_preserve_short_speaker(self):
        masks = np.array([[[1, 0, 0], [1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, np.nan]]])
        saved = masks.copy()
        actual = fast.speaker_masks(masks, 1)
        # 说话人 0 拥有两个干净帧，1 的干净帧恰等于阈值，需保留抢话帧。
        np.testing.assert_array_equal(actual[0], [[1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0]*5])
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(masks, saved)
        np.testing.assert_array_equal(fast.speaker_masks(masks, None), np.nan_to_num(masks).transpose(0, 2, 1))

    def test_layout(self):
        w = SimpleNamespace(duration=10, step=1, start=0)
        self.assertEqual(fast.window_layout(w, 44100, 2, 441001), (441000, 44100, 44099))
        self.assertEqual(fast.window_layout(w, 16000, 1, 8000), (160000, 16000, 152000))
        self.assertEqual(fast.window_layout(w, 16000, 2, 176000), (160000, 16000, 0))
        self.assertIsNone(fast.window_layout(w, 16000, 2, 176001))
        w.step = 0.123456
        self.assertIsNone(fast.window_layout(w, 44100, 2, 441001))
        w.start = 1
        self.assertIsNone(fast.window_layout(w, 16000, 1, 160000))

    @unittest.skipIf(torch is None, "缺 torch")
    def test_restore_on_failure(self):
        pipe = SimpleNamespace(_embedding=object(), segmentation_batch_size=32,
                               get_embeddings=lambda *args, **kwargs: "original")
        original = pipe.get_embeddings
        stats = {}
        with patch.object(fast, "_embeddings", side_effect=RuntimeError("CUDA out of memory")):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with fast.cuda_windows(pipe, stats):
                    self.assertEqual(pipe.segmentation_batch_size, 64)
                    self.assertEqual(pipe.get_embeddings({}, object()), "original")
                    raise RuntimeError("stop")
        self.assertIs(pipe.get_embeddings, original)
        self.assertEqual(pipe.segmentation_batch_size, 32)
        self.assertEqual(stats["cuda_windows_fallback"], "RuntimeError")
        with fast.cuda_windows(pipe, stats):
            self.assertIs(pipe.get_embeddings, original)


@unittest.skipUnless(torch is not None and torch.cuda.is_available()
                     and (q.PYANNOTE_DIR / "config.yaml").exists(), "需要 CUDA 和 community-1")
class CudaParity(unittest.TestCase):
    def test_turn_vectors(self):
        import soundfile as sf
        from pyannote.audio import Inference, Model
        from torchaudio.transforms import Resample

        fixtures = os.environ.get("AV2M_TEST_FIXTURES")
        if fixtures:
            path = Path(fixtures) / "dialog.wav"
            self.assertTrue(path.is_file(), f"指定的合成素材不存在：{path}")
        else:
            here = Path(__file__).resolve().parent
            path = here.parent.parent.parent / ".tmp/fixtures/dialog.wav"
            if (here / "av_to_transcript_and_minutes.py").is_file() or not path.is_file():
                self.skipTest("用 AV2M_TEST_FIXTURES 指定含 dialog.wav 的合成素材目录")
        wave, rate = sf.read(path, dtype="float32")
        self.assertEqual(wave.ndim, 1)
        self.assertGreaterEqual(len(wave) * 1000, 23277 * rate)
        beyond = len(wave) * 1000 // rate + 1000
        model = Model.from_pretrained(str(q.PYANNOTE_DIR / "embedding"))
        device = torch.device("cuda:0")
        infer = Inference(model, window="whole", device=device)
        turns = [(0, 499), (0, 500), (510, 1501), (1600, 4009), (10, 6874),
                 (320, 18001), (1099, 2503), (21002, 23277), (beyond, beyond + 1000)]
        for sr in (16000, 44100, 48000):
            with self.subTest(sr=sr):
                audio = Resample(rate, sr).to(device)(torch.from_numpy(wave).to(device)).cpu().numpy()
                expected = q._pyannote_embed_segments(infer, audio, sr, turns)
                stats = {}
                actual = fast.turn_embeddings(infer, audio, sr, turns, stats)
                self.assertEqual(set(actual), set(range(1, 8)))
                self.assertEqual(set(actual), set(expected))
                self.assertEqual(stats["embedded_turns"], len(actual))
                self.assertTrue(0 < stats["turn_batches"] < len(actual))
                sims = [float(np.dot(expected[i], actual[i])) for i in actual]
                self.assertTrue(np.isfinite(sims).all(), sims)
                print(f"{sr} Hz 最小声纹余弦相似度 {min(sims):.8f}")
                self.assertGreater(min(sims), 0.99999)
                self.assertTrue(all(not m._forward_hooks for m in model.resnet.modules()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
