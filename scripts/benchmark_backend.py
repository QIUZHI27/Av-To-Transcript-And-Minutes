"""合成数据基准。计时限本地工具函数和 SQLite，不包含 SDK 握手、传输或模型推理。"""
from contextlib import closing
import io
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
import tracemalloc
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import mcp_server as mcp
import meeting_index as index


def measure(fn, count):
    fn()  # 预热
    times = []
    for _ in range(count):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 3)


def paging(root):
    lines = [{"spk": i % 4, "start_ms": 1000 * i, "end_ms": i * 1000 + 990,
              "text": f"第{i}段，样例会议讨论技术开发、业务计划与后续安排。"} for i in range(20000)]
    job = {"job_id": "bench", "attempt": "0" * 32, "status": "completed", "source": "fixture.wav"}
    report = {"items": [{"source": job["source"], "work_dir": str(root), "artifacts": []}],
              "transcript": {"lines": lines}}
    raw = json.dumps(report, ensure_ascii=False).encode()
    query = mcp.build_server()._tool_manager.get_tool("transcribe_result").fn
    with patch.object(mcp, "JOBS_DIR", root):
        mcp.write_job("bench", job)

        def capture():
            mcp._capture(job, io.BytesIO(raw))
            mcp.write_job("bench", job)

        write_ms = measure(capture, 3)

        def page():
            result = query(job_id="bench", offset=18713, limit=100)
            if (result.total != len(lines) or result.segments != lines[18713:18813]
                    or not result.has_more or result.next_offset != 18813):
                raise AssertionError("分页内容、计数或下一页偏移不符")

        read_ms = measure(page, 15)
        tracemalloc.start()
        try:
            page()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return {"capture_ms": write_ms, "page_ms": read_ms, "page_peak_KiB": round(peak / 1024, 1)}


def updates(root):
    target = root / "one.md"
    target.write_text("[00:01] 甲：本次修订文本。\n" * 50, encoding="utf-8")
    db, _ = index.connect(root / "bench.db")
    with closing(db):
        index._index_file(db, target, True)
        with db:
            db.executemany("INSERT INTO segments(meeting_id,text) VALUES(?,?)",
                           ((i // 1000 + 2, f"样例记录 {i}") for i in range(100000)))

        def update():
            # -O 会移除 assert 及其参数，计时操作必须无条件执行。
            if index._index_file(db, target, True) != "added":
                raise AssertionError("未执行索引更新")

        elapsed = measure(update, 9)
        if db.execute("SELECT COUNT(*) FROM segments").fetchone()[0] != 100050:
            raise AssertionError("索引更新后记录数不符")
        return {"update_ms": elapsed}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        print(json.dumps(paging(root) | updates(root)))
