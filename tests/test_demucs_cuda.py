"""本机 GPU 回归。离线复用已缓存的 htdemucs，逐样本对照上游 Separator。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


class DemucsCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        offline = patch.dict(os.environ, HF_HUB_OFFLINE="1")
        offline.start()
        cls.addClassCleanup(offline.stop)
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest("需要 CUDA")
        import demucs_cuda as fast
        cls.fast = fast
        cls.torch = torch
        cls.sep = fast.separate.Separator(model="htdemucs", device="cuda:0")
        cls.model = cls.sep.model.models[0].to("cuda:0").eval()
        cls.rate = cls.model.samplerate
        cls.stride = int(0.75 * int(cls.model.segment * cls.rate))

    def compare(self, length, offset):
        torch = self.torch
        torch.manual_seed(1214)
        wav = torch.randn(2, length, device="cuda:0").mul_(0.1).cpu()
        with patch("random.randint", return_value=offset), torch.no_grad():
            _, stems = self.sep.separate_tensor(wav)
            vocals = stems.pop("vocals")
            expected = torch.stack((vocals, sum(stems.values()))).transpose(1, 2)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), patch.object(self.fast, "Replay", wraps=self.fast.Replay) as replay:
                actual, peaks, windows = self.fast.separate_stems(self.model, wav, "cuda:0")
            expected_windows = (length + self.rate // 2 - offset + self.stride - 1) // self.stride
            self.assertEqual(windows, expected_windows)
            self.assertEqual(replay.call_count, int(expected_windows >= self.fast.GRAPH_MIN_WINDOWS))
        self.assertEqual(actual.shape, (2, length, 2))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(peaks, expected.abs().amax(dim=(1, 2)), rtol=0, atol=0)

    def test_tail_and_shift(self):
        self.compare(137, 0)
        self.compare(8 * self.stride, self.rate // 2)
        self.compare(8 * self.stride + 1, self.rate // 2)

    def test_replay(self):
        self.compare(self.fast.GRAPH_MIN_WINDOWS * self.stride + 73, 1234)

    def test_pcm(self):
        # 两声道相反极性，跨写出批次，末尾尖峰必须调整全轨增益。
        with tempfile.TemporaryDirectory() as tmp:
            ref, hyp = (Path(tmp) / name for name in ("ref.wav", "hyp.wav"))
            x = self.torch.linspace(-0.99, 0.99, 2**20 + 1, device="cuda:0")
            frames = self.torch.stack((x, -x), dim=1).cpu()
            for peak in (0.99, 2.0):
                frames[-1, 0] = peak
                self.fast.separate.save_audio(frames.t(), ref, samplerate=self.rate)
                hyp.unlink(missing_ok=True)
                self.fast.write_pcm(hyp, frames, self.rate, frames.abs().max())
                self.assertGreater(ref.stat().st_size, 44)
                self.assertEqual(hyp.read_bytes(), ref.read_bytes())


if __name__ == "__main__":
    unittest.main()
