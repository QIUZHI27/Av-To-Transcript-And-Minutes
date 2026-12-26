"""离线检查批计划与断点。具备 CUDA 时额外验证浮点置信度和声纹掩码。"""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest

import numpy as np
import qwen_asr as q

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


class BatchTests(unittest.TestCase):
    def test_prefetch_during_generation(self):
        next_ready = threading.Event()

        def prepare(paths):
            if paths == ["a"]:
                next_ready.set()
            return tuple(paths)

        def generate(paths, ready):
            if paths == ["b"]:
                self.assertTrue(next_ready.wait(5))
            self.assertEqual(tuple(paths), ready)
            return [{"transcription": paths[0]}]

        result = q.run_qwen_batches(["a", "b"], [[1], [0]], generate, print, prepare=prepare)
        self.assertEqual([r["transcription"] for r in result], ["a", "b"])

    def test_prefetch_failure_and_oom(self):
        messages, attempts = [], []

        def prepare(paths):
            if paths == ["c"]:
                raise ValueError("preparation failed")
            return tuple(paths)

        def generate(paths, ready=None):
            attempts.append(list(paths))
            if len(paths) > 1:
                self.assertEqual(ready, ("b", "a"))
                raise RuntimeError("CUDA out of memory")
            self.assertIsNone(ready)
            return [{"transcription": paths[0]}]

        result = q.run_qwen_batches(list("abc"), [[1, 0], [2]], generate, messages.append,
                                    prepare=prepare)
        self.assertEqual([r["transcription"] for r in result], list("abc"))
        self.assertEqual(attempts, [["b", "a"], ["b"], ["a"], ["c"]])
        self.assertEqual(sum("预取失败" in m and "ValueError" in m for m in messages), 1)

    def test_limits(self):
        gib = 2**30
        for free, total, limit in [(9, 16, 64), (7, 16, 32), (9, 12, 32), (3, 8, 16), (2, 8, 8)]:
            self.assertEqual(q.qwen_batch_limits(free * gib, total * gib)[0], limit)

    def test_plan(self):
        durations = [500, 3000, 500, 7000, 1000, 15000]
        self.assertEqual(q.qwen_batch_plan(durations, 3, 9000), [[5], [3], [1, 4, 0], [2]])
        self.assertEqual(q.qwen_batch_plan(durations, 2), [[0, 1], [2, 3], [4, 5]])
        self.assertEqual(q.qwen_batch_plan([], 8), [])
        with self.assertRaises(ValueError):
            q.qwen_batch_plan([1], 0)

    def test_resume_and_oom(self):
        def single(paths):
            if len(paths) > 1:
                raise RuntimeError("CUDA out of memory")
            return [{"transcription": paths[0]}]

        paths = [str(i) for i in range(66)]
        plan = [[65, 64], list(reversed(range(64)))]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            src.write_bytes(b"fixture")
            checkpoint = q.PartialBatches(src, plan)
            checkpoint.save_batch(0, [{"transcription": "a"}, {"transcription": "b"}])
            checkpoint.save_batch(1, [{"transcription": "partial"}])
            self.assertIsNone(q.PartialBatches(src, plan[::-1]).load_done(0))
            result = q.run_qwen_batches(paths, plan, single, lambda _: None, q.PartialBatches(src, plan))
            self.assertEqual([r["transcription"] for r in result], paths[:64] + ["b", "a"])
            self.assertEqual(q.PartialBatches(src, plan).load_done(1),
                             [{"transcription": paths[i]} for i in plan[1]])

    def test_incomplete(self):
        with self.assertRaisesRegex(RuntimeError, "错配"):
            q.run_qwen_batches(["a", "b"], [[1, 0]], lambda _: [], print)
        with self.assertRaisesRegex(RuntimeError, "覆盖"):
            q.run_qwen_batches(["a"], [], lambda _: [], print)

    def test_identical_only(self):
        waves = np.array([[[0, 1]], [[0, 1]], [[0, 2]], [[0, 1]]], dtype=np.float32)
        keep, restore = q._waveform_runs(waves)
        np.testing.assert_array_equal(keep, [0, 2, 3])
        np.testing.assert_array_equal(waves[keep][restore], waves)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "需要 CUDA")
class CudaTests(unittest.TestCase):
    def test_greedy_confidence(self):
        conf = q.GreedyConfidence()
        scores = torch.tensor([[[0., 2., 1.], [3., 1., 2.]],
                               [[0., 0., 9.], [0., 2., 1.]]], device="cuda")
        for step in scores:
            self.assertIs(conf(None, step), step)
            self.assertEqual(conf.steps[-1].numel(), 2)
        ids = scores.argmax(-1).T
        expected = scores.log_softmax(-1).amax(-1)
        np.testing.assert_allclose(conf.probabilities(ids, [1, 2]),
                                   [expected[0, 0].exp().item(), expected[:, 1].mean().exp().item()],
                                   rtol=1e-6)
        np.testing.assert_allclose(conf.probabilities(ids, None), expected.mean(0).exp().tolist())

    def test_independent_masks(self):
        try:
            from pyannote.audio.core.inference import BaseInference
        except ModuleNotFoundError as exc:
            if exc.name not in {"pyannote", "pyannote.audio"}:
                raise
            self.skipTest("需要 pyannote.audio")

        class WeSpeakerResNet34:
            training = False
            hparams = SimpleNamespace(dither=0)

            def forward_frames(self, waves):
                self.seen = len(waves)
                return waves[:, 0]

            def forward_embedding(self, frames, weights):
                return frames * weights

        class Original(BaseInference):
            device = torch.device("cuda")
            model_ = WeSpeakerResNet34()

            def __call__(self, waveforms, masks=None):
                return "fallback"

        pipe = SimpleNamespace(_embedding=Original())
        stats = {}
        q._share_wespeaker_frames(pipe, stats)
        waves = torch.tensor([[[1., 2.]], [[1., 2.]], [[3., 4.]]])
        masks = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
        np.testing.assert_array_equal(pipe._embedding(waves, masks), [[1, 0], [0, 2], [3, 4]])
        self.assertEqual(pipe._embedding.model_.seen, 2)
        self.assertEqual(stats["shared_windows"], 1)
        self.assertEqual(pipe._embedding(waves[:1], masks[:1]), "fallback")
        self.assertEqual(pipe._embedding(waves, None), "fallback")


if __name__ == "__main__":
    unittest.main(verbosity=2)
