import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import av_to_transcript_and_minutes as pipe
import run_state as state
import docx_delivery


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "录音.wav"
        self.src.write_bytes(b"abc")
        self.out = self.root / "out"
        self.folder = self.out / "录音"
        self.md = self.folder / "会议原文-录音.md"

    def test_e2e_requires_exact_status_and_source(self):
        import test_pipeline_e2e as e2e
        item = dict(status="skip", source=str(self.src), work_dir=str(self.folder), runtime={})
        summary = dict(completed=0, skipped=1, failed=0, redocx=0, resrt=0, novoice=0, no_audio_track=0)
        report = dict(success=True, exit_code=0, items=[item], summary=summary, options={"engine": "qwen"},
                      gpu_check={"device": "cuda:0"})
        for rc, changes, expected in (
            (0, {}, True), (1, {}, False),
            (0, {"summary": dict(summary, skipped=10)}, False),
            (0, {"summary": dict(summary, failed=1)}, False),
            (0, {"items": [dict(item, source="other.wav")]}, False),
            (0, {"items": [dict(item, status="done")]}, False),
            (0, {"items": [dict(item, runtime={"asr": "inference"})]}, False),
        ):
            proc = subprocess.CompletedProcess([], rc, json.dumps(dict(report, **changes)), "跳过 1")
            with self.subTest(rc=rc, changes=changes), patch.object(e2e, "fails", []), \
                    patch.object(e2e.subprocess, "run", return_value=proc), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(e2e.run_pipeline(self.src, self.out, "重跑", skip=True), expected)
                self.assertEqual(not e2e.fails, expected)

    def test_source_ownership(self):
        other = self.root / "B" / self.src.name
        other.parent.mkdir()
        other.write_bytes(self.src.read_bytes())
        a = state.workspace(self.src, self.out, "direct")
        b = state.workspace(other, self.out, "direct")
        c = state.workspace(self.src, self.out, "htdemucs")
        self.assertEqual(a, state.workspace(self.src, self.out, "direct"))
        self.src.write_bytes(b"axc")
        d = state.workspace(self.src, self.out, "direct")
        self.assertEqual(len({item[0] for item in (a, b, c, d)}), 4)

    def test_clean_delivery(self):
        def render(root):
            (root / "人声.wav").write_bytes(b"scratch")
            (root / "manifest.json").write_text("{}")
            path = root / "原文.docx"
            with ZipFile(path, "w") as package:
                package.writestr("word/document.xml", "<document><t>demo</t></document>")
                package.writestr("word/styles.xml", '<w:sz w:val="24"/><w:color w:val="000000"/>')
            return path

        extra = render(self.root).rename(self.root / "总结.docx")
        self.out.mkdir()
        old = self.out / "原文.docx"
        old.write_bytes(b"existing")
        paths = docx_delivery.deliver(self.out, render, extra)
        self.assertEqual([p.name for p in paths], ["原文（2）.docx", "总结.docx"])
        self.assertEqual(set(self.out.iterdir()), {old, *paths})
        self.assertEqual(old.read_bytes(), b"existing")
        self.assertEqual(extra.read_bytes(), paths[1].read_bytes())
        with ZipFile(paths[0]) as result:
            self.assertEqual(result.read("word/styles.xml"), b'<w:color w:val="000000"/><w:sz w:val="24"/>')
        self.assertEqual((self.root / "人声.wav").read_bytes(), b"scratch")

    def test_no_delivery_on_bad_docx(self):
        def empty(root):
            path = root / "原文.docx"
            with ZipFile(path, "w") as package:
                package.writestr("word/document.xml", "<document><t> </t></document>")
            return path
        with self.assertRaisesRegex(RuntimeError, "为空"):
            docx_delivery.deliver(self.out, empty)
        with self.assertRaisesRegex(RuntimeError, "本次任务"):
            docx_delivery.deliver(self.out, lambda _: self.src)
        self.assertFalse(list(self.out.iterdir()))
        self.assertEqual(self.src.read_bytes(), b"abc")

    def test_pipeline_policy(self):
        opts = dict(engine=None, require_gpu=True, diarize_engine="pyannote")
        with patch.dict(os.environ, AV2M_PIPELINE="1"), patch.object(pipe, "asr_worker") as worker:
            self.assertTrue(pipe.start_pipeline(opts))
            worker.return_value.preload.assert_called_once()
            for changes in ({"engine": "cloud"}, {"require_gpu": False},
                            {"diarize_engine": "campp"}, {"no_diarize": True}):
                self.assertFalse(pipe.start_pipeline(opts | changes))
            os.environ["AV2M_PIPELINE"] = "0"
            self.assertFalse(pipe.start_pipeline(opts))
            worker.assert_called_once()

    def test_preload_protocol(self):
        script = self.root / "worker.py"
        script.write_text(
            "import os, sys, json\n"
            "for line in sys.stdin:\n"
            "    job = json.loads(line)\n"
            "    if job.get('op') == 'shutdown': break\n"
            "    print(json.dumps({'ok': True, 'stdout': os.getenv('AV2M_PRELOAD')}), flush=True)\n",
            encoding="utf-8")
        worker = pipe.AsrWorker(script, timeout_s=5)
        self.addCleanup(worker.close)
        self.assertTrue(worker.preload())
        pid = worker.proc.pid
        self.assertTrue(worker.preload())
        self.assertEqual(worker.proc.pid, pid)
        self.assertEqual(worker.run(self.src, []), (True, None, "1"))
        self.assertEqual(worker.jobs, 1)
        proc = worker.proc
        worker.close()
        self.assertEqual(proc.returncode, 0)
        self.assert_worker_released(worker, proc)

    def assert_worker_released(self, worker, proc):
        # 持有 Popen 引用，避免垃圾回收替实现关管道而掩盖泄漏。
        self.assertIsNone(worker.proc)
        self.assertIsNotNone(proc.returncode)
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)

    def test_worker_failure_releases_pipes_before_fallback(self):
        script = self.root / "worker.py"
        for mode, reply in (("timeout", "time.sleep(60)"), ("eof", "sys.exit(1)"),
                            ("protocol", "print('bad', flush=True)"),
                            ("wrong_type", "print('[]', flush=True)")):
            with self.subTest(mode=mode):
                script.write_text("import sys, time\nfor line in sys.stdin:\n    " + reply + "\n",
                                  encoding="utf-8")
                worker = pipe.AsrWorker(script, timeout_s=0.2 if mode == "timeout" else 5)
                self.addCleanup(worker.close)
                self.assertTrue(worker.preload())
                proc = worker.proc
                self.assertIsNone(worker.run(self.src, []))
                self.assertTrue(worker.broken)
                self.assert_worker_released(worker, proc)
                self.assertIsNone(worker.run(self.src, []))
                self.assertFalse(worker.preload())

    def test_worker_pool_switch_and_repeated_shutdown(self):
        script = self.root / "worker.py"
        script.write_text("import sys\nsys.stdin.readline()\n", encoding="utf-8")
        pool = pipe.WorkerPool()
        self.addCleanup(pool.shutdown)
        first = pool.get(script)
        self.addCleanup(first.close)
        self.assertTrue(first.preload())
        proc = first.proc
        self.assertIs(pool.get(script), first)
        other = self.root / "other.py"
        other.write_bytes(script.read_bytes())
        second = pool.get(other)
        self.assert_worker_released(first, proc)
        self.assertTrue(second.preload())
        proc = second.proc
        pool.shutdown()
        pool.shutdown()
        self.assert_worker_released(second, proc)

    def test_worker_shutdown_after_batch_exception(self):
        script = self.root / "worker.py"
        script.write_text("import sys\nsys.stdin.readline()\n", encoding="utf-8")
        pool = pipe.WorkerPool()
        self.addCleanup(pool.shutdown)
        worker = pool.get(script)
        self.assertTrue(worker.preload())
        proc = worker.proc
        with patch.object(pipe, "_worker_pool", pool), patch.object(
                pipe, "_main", side_effect=RuntimeError("batch failed")):
            with self.assertRaisesRegex(RuntimeError, "batch failed"):
                pipe.main()
        self.assert_worker_released(worker, proc)

    def test_worker_broken_input_and_shutdown_timeout(self):
        script = self.root / "worker.py"
        script.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
        worker = pipe.AsrWorker(script, timeout_s=5)
        self.addCleanup(worker.close)
        self.assertTrue(worker.preload())
        proc = worker.proc
        wait = proc.wait

        def short_wait(timeout):
            # 只缩短主动退出的等待，强杀后仍真实等待进程结束。
            return wait(timeout=0 if timeout == 10 else timeout)

        with patch.object(proc, "wait", side_effect=short_wait):
            worker.close()
        self.assert_worker_released(worker, proc)
        self.assertTrue(worker.preload())
        proc = worker.proc
        proc.stdin.close()
        self.assertIsNone(worker.run(self.src, []))
        self.assert_worker_released(worker, proc)

    def test_worker_job_error_still_reuses_process(self):
        script = self.root / "worker.py"
        script.write_text(
            "import sys, json\nfor line in sys.stdin:\n"
            "    if json.loads(line).get('op') == 'shutdown': break\n"
            "    print(json.dumps({'ok': False, 'error': 'bad audio'}), flush=True)\n",
            encoding="utf-8")
        worker = pipe.AsrWorker(script, timeout_s=5)
        self.addCleanup(worker.close)
        self.assertEqual(worker.run(self.src, []), (False, "bad audio", ""))
        proc = worker.proc
        self.assertEqual(worker.run(self.src, []), (False, "bad audio", ""))
        self.assertIs(worker.proc, proc)
        self.assertFalse(worker.broken)
        worker.kill()
        worker.kill()
        self.assert_worker_released(worker, proc)

    def test_real_worker_rejects_bad_input_then_shuts_down(self):
        script = Path(pipe.__file__).parent / "skills/funasr-transcribe/scripts/qwen_asr.py"
        worker = pipe.AsrWorker(script, env_factory=lambda: pipe.child_env(AV2M_PRELOAD="0"))
        self.addCleanup(worker.close)
        proc = worker._start()
        for data in ("not-json", "[]"):
            proc.stdin.write(data + "\n")
            proc.stdin.flush()
            line, timed_out = worker._readline_timeout(proc, 10)
            self.assertFalse(timed_out)
            reply = json.loads(line)
            self.assertIs(reply["ok"], False)
            self.assertTrue(reply["error"])
        worker.close()
        self.assertEqual(proc.returncode, 0)
        self.assert_worker_released(worker, proc)

    def test_demucs_gpu_stats(self):
        stats = {"demucs_backend": "cuda_graph", "demucs_peak_mib": 800.5}
        (self.root / "demucs.json").write_text(json.dumps(stats), encoding="utf-8")
        with patch.dict(os.environ, AV2M_DEMUCS_CUDA="1"), patch.object(pipe, "run_child") as child:
            result = pipe.run_demucs("demucs", "htdemucs", self.src, self.root, True)
        child.assert_called_once()
        cmd = child.call_args.args[0]
        self.assertEqual(Path(cmd[1]).name, "demucs_cuda.py")
        self.assertEqual(cmd[2:4], ["--device", "cuda:0"])
        self.assertEqual(result["demucs_peak_mib"], stats["demucs_peak_mib"])
        self.assertGreaterEqual(result["demucs_s"], 0)

    def test_demucs_gpu_fallback(self):
        failed = subprocess.CalledProcessError(1, "helper")
        with patch.dict(os.environ, AV2M_DEMUCS_CUDA="1"), patch.object(pipe, "_degraded") as warn, \
                patch.object(pipe, "run_child", side_effect=[failed, None, failed, failed]) as child:
            result = pipe.run_demucs("demucs", "htdemucs", self.src, self.root, True)
            warn.assert_called_once()
            self.assertEqual(child.call_count, 2)
            self.assertEqual(child.call_args.args[0], ["demucs", *child.call_args_list[0].args[0][2:]])
            self.assertEqual(result["demucs_backend"], "cli")
            with self.assertRaises(subprocess.CalledProcessError):
                pipe.run_demucs("demucs", "htdemucs", self.src, self.root, True)
            self.assertEqual(child.call_count, 4)

    def test_demucs_cli(self):
        for gpu, model, enabled in [(True, "htdemucs", "0"), (False, "htdemucs", "1"),
                                    (True, "htdemucs_ft", "1")]:
            with patch.dict(os.environ, AV2M_DEMUCS_CUDA=enabled), patch.object(pipe, "run_child") as child:
                pipe.run_demucs("demucs", model, self.src, self.root, gpu)
                child.assert_called_once()
                cmd = child.call_args.args[0]
                self.assertEqual(cmd[0], "demucs")
                self.assertIn(model, cmd)
                self.assertEqual("cuda:0" in cmd, gpu)

    def test_old_outputs(self):
        self.folder.mkdir(parents=True)
        self.md.write_text("保留", encoding="utf8")
        self.assertNotEqual(state.workspace(self.src, self.out, "direct")[0], self.out)
        self.assertEqual(self.md.read_text(encoding="utf8"), "保留")

    def test_keys(self):
        self.assertNotEqual(pipe.asr_cache_name(engine="cloud"), pipe.asr_cache_name(engine="qwen"))
        self.assertNotEqual(pipe.asr_cache_name(engine="auto"), pipe.asr_cache_name(engine="qwen"))
        self.assertNotEqual(pipe.asr_cache_name(extra=["a b"]), pipe.asr_cache_name(extra=["a","b"]))
        for key in ("names", "hotwords", "raw_transcript", "low_conf_mark", "engine", "corrections"):
            self.assertNotEqual(state.job_key({}), state.job_key({key: "changed"}))
        self.assertEqual(state.job_key({}), state.job_key({"extra": ["--max-line", "12"]}))
        self.assertNotEqual(state.alignment_key({}), state.alignment_key({"max_line": 12}))

    def test_cloud_output_key(self):
        """真实入口到出稿标记，换云端模型不能直接跳过旧的成稿。"""
        state.workspace(self.src, self.out, "direct")
        (self.folder / "人声.wav").touch()
        selected = []

        def render(folder, stem, force, meeting, opts, **kwargs):
            extra = opts["extra"]
            selected.append(extra[extra.index("--cloud-model") + 1])
            self.md.write_text(selected[-1], encoding="utf-8")
            self.md.with_suffix(".docx").write_text(selected[-1], encoding="utf-8")
            return "done"

        def run(*extra):
            argv = ["av", str(self.src), "-o", str(self.out), "--no-separate", "--meeting", *extra]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pipe.main(), 0)
            return json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))

        with patch.dict(os.environ, ASR_ENGINE="cloud"), \
             patch.object(pipe, "pyannote_available", return_value=True) as probe, \
             patch.object(pipe, "probe_audio_codec", return_value="wav"), \
             patch.object(pipe, "handle_minutes_sidecars"), \
             patch.object(pipe, "transcribe_and_write_article", side_effect=render):
            self.assertEqual(run()["options"]["cloud_model"], "filetrans")
            self.assertEqual(run("--cloud-model", "auto")["summary"]["skipped"], 1)
            self.assertEqual(run("--cloud-model", "understanding")["summary"]["completed"], 1)
            self.assertEqual(run("--asr-extra=--cloud-model=understanding")["summary"]["skipped"], 1)
            self.assertEqual(run("--cloud-model", "omni")["summary"]["completed"], 1)
            url = "https://example.invalid/a.wav?Signature=fixture-secret"
            self.assertEqual(run("--cloud-url", url)["options"]["cloud_model"], "filetrans")
            self.assertEqual(selected, ["filetrans", "understanding", "omni", "filetrans"])
            probe.assert_called_once()  # 只有 Omni 需要本地分人
            for path in self.out.rglob("*.json"):
                self.assertNotIn(b"fixture-secret", path.read_bytes())

    def test_dict(self):
        path = self.root / "词典"
        path.write_text("# 注释\n么=>小\n么哒=>测试\n", encoding="utf-8-sig")
        rules = state.corrections(path, "么哒=>魔搭")
        self.assertEqual(state.correct({"text":"么哒社区"}, rules)["text"], "魔搭社区")

    def test_minutes(self):
        (self.root / "纪要-周会-20261201.docx").touch()
        self.assertIsNone(pipe._find_minutes(self.root, None, "原文-周会-20261202"))

    def test_gpu_guard(self):
        with patch.dict(sys.modules, {"torch": None}):
            with self.assertRaisesRegex(RuntimeError, "GPU 检查失败"):
                state.require_cuda()

    def test_ffmpeg_staging(self):
        video = self.root / "track.mp4"
        audio = self.root / "track.m4a"
        video.write_bytes(b"original")
        outputs = [(["-an"], video), (["-vn"], audio)]

        def partial(cmd, **kwargs):
            Path(cmd[cmd.index("-an") + 1]).write_bytes(b"video")

        def successful(cmd, **kwargs):
            partial(cmd)
            Path(cmd[cmd.index("-vn") + 1]).write_bytes(b"audio")

        with patch.object(pipe, "run_child", side_effect=partial):
            with self.assertRaisesRegex(RuntimeError, "FFmpeg"):
                pipe._ffmpeg_outputs(self.src, outputs)
        self.assertEqual(video.read_bytes(), b"original")
        self.assertFalse(audio.exists())
        self.assertFalse(list(self.root.glob(".av-media-*")))
        with patch.object(pipe, "run_child", side_effect=successful) as child:
            pipe._ffmpeg_outputs(self.src, outputs)
            child.assert_called_once()
        self.assertEqual((video.read_bytes(), audio.read_bytes()), (b"video", b"audio"))

    def test_cache_and_flat(self):
        state.workspace(self.src, self.out, "direct")
        wav = self.folder / "人声_转写用.wav"
        wav.write_bytes(b"wave")
        (self.folder / "人声.wav").touch()
        (self.folder / ".av-loudness.json").write_text("{}")
        cache = self.folder / pipe.asr_cache_name()
        cache.write_text(json.dumps({"lines": [{"spk": 0, "start_ms": 0, "end_ms": 3333,
                         "text": "欢迎来到么哒社区。"}], "_source_fp": pipe.audio_fingerprint(wav)}))
        original = cache.read_bytes()
        def process(**opts):
            return pipe.separate_one(self.src, self.out, False, meeting=True,
                                     no_separate=True, opts=opts)
        with patch.object(pipe, "render_docx", side_effect=lambda md, word: word.write_bytes(md.read_bytes())), \
             patch.object(pipe, "probe_audio_codec", return_value="wav"), \
             patch.object(pipe, "estimate_snr_db", return_value=None), \
             patch.object(pipe, "asr_worker", side_effect=AssertionError("不应启动识别")):
            self.assertEqual(process(), "done")
            self.assertEqual(process(), "skip")
            self.md.with_suffix(".docx").unlink()
            with patch.object(pipe, "probe_audio_codec", side_effect=AssertionError("不应重读音轨")):
                self.assertEqual(process(), "redocx")
                self.assertTrue(self.md.with_suffix(".docx").is_file())
            runtime = {}
            self.assertEqual(process(include_transcript=True, runtime=runtime), "skip")
            self.assertEqual(runtime["asr"], "cache")
            self.assertIn("么哒", runtime["transcript"]["lines"][0]["text"])
            self.assertEqual(process(corrections=[("么哒", "魔搭")], include_transcript=True,
                                     runtime=runtime), "done")
            self.assertIn("魔搭", runtime["transcript"]["lines"][0]["text"])
            self.assertIn("魔搭", self.md.read_text("utf8"))
            self.assertEqual(original, cache.read_bytes())
            self.assertEqual(process(names="0=小王"), "done")
            self.assertIn("小王", self.md.read_text("utf8"))
            self.assertIn("么哒", self.md.read_text("utf8"))
            private = self.folder / "手写.md"
            private.write_text("keep")
            self.assertEqual(process(flat=True, rttm=True), "done")
            self.assertTrue(self.src.with_name("会议原文-录音.rttm").is_file())
            self.assertEqual(private.read_text(), "keep")
            self.md.write_text("edit")
            with self.assertRaisesRegex(RuntimeError, "手工修改"):
                process(names="0=小李")
            self.assertEqual(self.md.read_text(), "edit")


if __name__ == "__main__":
    unittest.main()
