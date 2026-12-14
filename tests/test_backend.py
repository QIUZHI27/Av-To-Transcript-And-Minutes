"""隔离目录中的后端回归。真实子进程模拟管线输出，不加载模型或读取业务词表。"""
import concurrent.futures
import importlib.util
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import mcp_server as m
import meeting_index as index
import run_state


class Sandbox(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "demo.wav"
        self.src.write_bytes(b"fixture")
        self.db = self.root / "index.db"
        for name, value in (("ROOT", self.root), ("JOBS_DIR", self.root / "jobs"),
                            ("PIPELINE", self.root / "stub.py")):
            ctx = patch.object(m, name, value)
            ctx.start()
            self.addCleanup(ctx.stop)


class Storage(Sandbox):
    def test_atomic_failure(self):
        target = self.root / "test.json"
        run_state.write_json(target, {"ok": True})
        with self.assertRaises(TypeError):
            run_state.write_json(target, {"bad": object()})
        self.assertEqual(run_state.read_state(target), {"ok": True})
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_identity(self):
        self.src.write_bytes(b"a" * 1500000)
        old = m.job_key(self.src, {})
        with self.src.open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"b")
        self.assertNotEqual(old, m.job_key(self.src, {}))
        other = self.root / "copy.wav"
        other.write_bytes(self.src.read_bytes())
        old = m.job_key(self.src, {})
        self.assertNotEqual(old, m.job_key(other, {}))
        (self.root / "replace_dict.txt").write_text("a=>b")
        self.assertNotEqual(old, m.job_key(self.src, {}))

    def test_prune(self):
        for jid, status in (("active", "running"), ("waiting", "queued"), ("old", "completed"),
                            ("private", "failed"), ("current", "completed")):
            m.write_job(jid, dict(job_id=jid, status=status, created_at="2" if jid == "current" else "1"))
            (m.job_dir(jid) / "run.log").write_bytes(b"z" * (3 << 20))
        (m.job_dir("private") / "private.md").write_text("keep")
        (m.JOBS_DIR / "foreign").mkdir()
        self.assertEqual(m.prune_jobs(1)["removed"], 1)
        self.assertFalse(m.job_dir("old").exists())
        for jid in ("active", "waiting"):
            self.assertEqual((m.job_dir(jid) / "run.log").stat().st_size, 3 << 20)
        self.assertTrue((m.job_dir("private") / "private.md").is_file())
        self.assertTrue((m.JOBS_DIR / "foreign").is_dir())
        self.assertLessEqual((m.job_dir("current") / "run.log").stat().st_size, m.RUN_LOG_MAX_BYTES)

    def test_legacy_lookup(self):
        with self.assertRaises(ValueError):
            m.read_job("../foreign")
        job = dict(source=str(self.src), output=str(self.root))
        run_state.write_json(self.root / "转写结果-b.json", {"text": "foreign"})
        self.assertEqual(m.read_transcript(job), (None, None))
        base = self.root / self.src.stem
        base.mkdir()
        run_state.write_json(base / "转写结果.json", {"text": "own"})
        self.assertEqual(m.read_transcript(job)[0]["lines"][0]["text"], "own")
        run_state.write_json(base / "转写结果_2.json", {"text": "ambiguous"})
        self.assertEqual(m.read_transcript(job), (None, None))

    def test_index(self):
        f = self.root / "demo.md"
        f.write_text("[59:03] 甲：旧版\n\n延续段\n[1:01:05] 乙：新发言", encoding="utf8")
        self.assertEqual(index.load_source(f)[0][1]["ts"], "1:01:05")
        stamp = f.stat().st_mtime_ns
        def run(cmd, *args):
            return index.main(["--db", str(self.db), cmd, *args])
        run("add", str(f))
        self.assertEqual(run("search", "延续段", "--speaker", "甲"), 0)
        self.assertEqual(run("search", "%"), 1)
        self.assertEqual(run("search", "_"), 1)
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("INSERT INTO action_items(meeting_id,task) VALUES(1,'stale')")
            db.commit()
        f.write_text("[1:02:05] 乙：新版占比20%", encoding="utf8")
        os.utime(f, ns=(stamp, stamp + 100000000))
        run("add", str(f))
        self.assertEqual(run("search", "旧版"), 1)
        self.assertEqual(run("search", "%"), 0)
        self.assertEqual(run("search", "新版占比", "--speaker", "乙"), 0)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("select count(*) from action_items").fetchone()[0], 0)
            self.assertEqual(db.execute("select count(*) from meetings").fetchone()[0], 1)

    def test_parallel_index_and_bad_files(self):
        (self.root / "bad.json").write_text('{"lines": [1]}')
        (self.root / "list.json").write_text('[]')
        run_state.write_json(self.root / "转写结果.json", {"text": "单人全文"})
        run_state.write_json(self.root / "other.json", {"segments": [{"start_ms": 3725000.2, "text": "abc"}]})
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(index.main, ["add", str(self.root), "--db", str(self.db)]) for _ in range(4)]
            self.assertEqual([j.result(timeout=15) for j in jobs], [0] * 4)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("select count(*) from segments").fetchone()[0], 2)
            self.assertEqual(db.execute("select ts from segments where text='abc'").fetchone()[0], "1:02:05")


STUB = """
import json, sys, time
from pathlib import Path
src = Path(sys.argv[1])
with Path('starts').open('a') as stream:
    stream.write(src.name + '\\n')
if Path('hold').exists():
    for i in range(300):
        if not Path('hold').exists():
            break
        time.sleep(.05)
if Path('fail').exists():
    print('x' * 3000000 + 'STOP', file=sys.stderr)
    sys.exit(1)
md = Path('demo.md').resolve()
text = sys.argv[sys.argv.index('--replace') + 1] if '--replace' in sys.argv else 'OK'
md.write_text(text)
print(json.dumps({'items':[{'source':str(src), 'artifacts':[str(md)], 'work_dir':str(md.parent)}],
                  'transcript':{'text':text}}))
"""


@unittest.skipUnless(m._PYDANTIC_OK and importlib.util.find_spec("filelock"),
                     "requires mcp extra")
class Jobs(Sandbox):
    def setUp(self):
        super().setUp()
        m.PIPELINE.write_text(STUB, encoding="utf8")
        self.hold = self.root / "hold"
        self.addCleanup(self.finish)

    def finish(self):
        self.hold.unlink(missing_ok=True)
        self.wait(lambda: not m._pending.unfinished_tasks)

    def wait(self, condition):
        until = time.monotonic() + 12
        while not condition():
            if time.monotonic() > until:
                self.fail("任务未在期限内达到预期状态")
            time.sleep(.05)

    def test_submit_and_snapshot(self):
        self.hold.touch()
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            results = list(pool.map(lambda _: m.start_job(self.src, {}), range(8)))
        self.assertEqual(sum(not d.get("reused") for _, d in results), 1)
        jid = results[0][0]
        self.wait(lambda: (self.root / "starts").exists())
        # 模拟另一个客户端进程同时投递。
        snippet = ("import sys;sys.path.insert(0,sys.argv[1]);import mcp_server as m;"
                   "m.ROOT=m.Path.cwd();print(m.start_job(sys.argv[2],{})[1]['reused'])")
        result = subprocess.check_output([sys.executable, "-c", snippet, str(TOOLS), str(self.src)],
                                         cwd=self.root, env=os.environ | {"AV2M_JOBS": str(m.JOBS_DIR)},
                                         timeout=10)
        self.assertEqual(result.strip(), b"True")
        self.finish()
        self.assertEqual((self.root / "starts").read_text().splitlines(), ["demo.wav"])
        self.assertEqual(m.cancel_job(jid), ("completed", False))
        self.assertTrue(m.start_job(self.src, {})[1]["reused"])
        other, _ = m.start_job(self.src, {"replace": "a=>b"})
        self.finish()
        self.assertEqual(m.read_transcript(m.read_job(jid))[0]["lines"][0]["text"], "OK")
        self.assertEqual(m.read_transcript(m.read_job(other))[0]["lines"][0]["text"], "a=>b")
        self.assertEqual(m._find_artifact(jid, ("转写文稿",), (".md",)).read_text(), "OK")
        self.assertFalse(m.start_job(self.src, {})[1].get("reused"))
        self.finish()
        self.assertEqual((self.root / "demo.md").read_text(), "OK")

    def test_cancel_and_retry(self):
        self.hold.touch()
        jid, _ = m.start_job(self.src, {})
        self.wait(lambda: (self.root / "starts").exists())
        other, _ = m.start_job(self.src, {"meeting": True})
        self.assertEqual(m.read_job(other)["status"], "queued")
        self.assertEqual(m.cancel_job(other), ("cancelled", False))
        self.assertEqual(m.cancel_job(jid), ("cancelled", True))
        self.finish()
        self.assertEqual((self.root / "starts").read_text().splitlines(), ["demo.wav"])
        self.assertEqual(m.read_job(other)["status"], "cancelled")
        m.start_job(self.src, {})
        self.finish()
        self.assertEqual(m.read_job(jid)["status"], "completed")

    def test_snapshot_missing_and_changed_source(self):
        jid, _ = m.start_job(self.src, {})
        self.finish()
        (m.job_dir(jid) / "result.json").unlink()
        self.assertFalse(m.start_job(self.src, {})[1].get("reused"))
        self.finish()
        self.assertTrue((m.job_dir(jid) / "result.json").is_file())
        with m._lock(".runner.lock"):
            other, _ = m.start_job(self.src, {"meeting": True})
            self.src.write_bytes(b"modified")
        self.finish()
        self.assertEqual(m.read_job(other)["status"], "failed")
        self.assertIn("排队期间", m.read_job(other)["error"])
        self.assertEqual((self.root / "starts").read_text().splitlines(), ["demo.wav"] * 2)

    def test_fail_and_retry(self):
        fail = self.root / "fail"
        fail.touch()
        jid, _ = m.start_job(self.src, {})
        self.finish()
        data = m.read_job(jid)
        self.assertEqual(data["status"], "failed")
        self.assertTrue(data["error"].endswith("STOP"))
        self.assertLessEqual(len(data["error"]), 65536)
        self.assertLessEqual((m.job_dir(jid) / "run.log").stat().st_size, m.RUN_LOG_MAX_BYTES)
        fail.unlink()
        m.start_job(self.src, {})
        self.finish()
        self.assertEqual(m.read_job(jid)["status"], "completed")

    def test_timeout_and_recovery(self):
        self.hold.touch()
        with patch.object(m, "JOB_TIMEOUT", 1):
            jid, _ = m.start_job(self.src, {})
            self.wait(lambda: m.read_job(jid)["status"] == "failed")
        self.assertIn("TimeoutError", m.read_job(jid)["error"])
        self.finish()
        m.write_job(jid, dict(job_id=jid, status="running", attempt="a" * 32))
        self.assertEqual(m.job_status(jid)["status"], "failed")
        self.assertFalse(m.start_job(self.src, {})[1].get("reused"))
        self.finish()
        self.assertEqual(m.read_job(jid)["status"], "completed")


if __name__ == "__main__":
    unittest.main()
