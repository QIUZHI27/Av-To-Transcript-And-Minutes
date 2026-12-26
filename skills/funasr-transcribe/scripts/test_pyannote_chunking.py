#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pyannote 分块与重叠区间逻辑的纯函数单测（不加载模型，只验算法）。

运行: python skills/funasr-transcribe/scripts/test_pyannote_chunking.py
可选依赖 pyannote.core（仅实际 API 对照需要）。分块走 run_pyannote，模拟文件和模型。

守住两条实测踩过的 API 事实：
  ① Annotation.get_overlap() 的结果可直接迭代 Segment。
  ② 分块时块间重叠必须小于块长，否则步进为 0/负数会死循环。
"""
import pathlib
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import qwen_asr as q  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {name} {detail if not cond else ''}")
    if not cond:
        fails.append(name)


def compute_spans(total_s, chunk_s, overlap_s):
    """记录真实分块路径的读取位置，不读音频、不加载模型。"""
    class Overlap(float):
        def __rsub__(self, length):
            # 若防护回退，先报错，避免测试自身因非正步长卡死。
            if length <= self:
                raise AssertionError("未修正大于或等于块长的重叠")
            return length - float(self)

    spans = []

    def read(path, *, start, frames, **kwargs):
        spans.append((start / 16000, (start + frames) / 16000))
        return SimpleNamespace(size=0), 16000

    sf = SimpleNamespace(info=lambda _: SimpleNamespace(samplerate=16000, frames=total_s * 16000),
                         read=read)
    with tempfile.TemporaryDirectory() as td, \
            patch.object(q, "PYANNOTE_DIR", pathlib.Path(td)), \
            patch.dict(sys.modules, {"soundfile": sf, "torch": Mock(), "pyannote.audio": Mock()}):
        (pathlib.Path(td) / "config.yaml").touch()
        q.run_pyannote("fixture.wav", "mock", chunk_s=chunk_s, overlap_s=Overlap(overlap_s))
    return spans


def test_spans():
    print("[1] 分块规划")
    for total, chunk, overlap, expected in (
        (100, 900, 30, [(0, 100)]),
        (900, 900, 30, [(0, 900)]),
        (901, 900, 30, [(0, 900), (870, 901)]),
        (2000, 0, 30, [(0, 2000)]),
        (2000, 900, 30, [(0, 900), (870, 1770), (1740, 2000)]),
        (2000, 900, 900, [(0, 900), (450, 1350), (900, 1800), (1350, 2000)]),
        (2000, 900, 950, [(0, 900), (450, 1350), (900, 1800), (1350, 2000)]),
    ):
        actual = compute_spans(total, chunk, overlap)
        check(f"总长 {total}s 块长 {chunk}s 重叠 {overlap}s", actual == expected, actual)


def test_overlap_api():
    print("[2] get_overlap 的真实 API（返回 Timeline，可迭代 Segment）")
    try:
        from pyannote.core import Annotation, Segment
    except ModuleNotFoundError as e:
        if e.name not in {"pyannote", "pyannote.core"}:
            raise
        print("  SKIP 未安装 pyannote.core")
        return False
    ann = Annotation()
    ann[Segment(0, 5), "A"] = "A"
    ann[Segment(3, 8), "B"] = "B"
    ov = ann.get_overlap()
    check("get_overlap 返回可迭代对象", hasattr(ov, "__iter__"), type(ov).__name__)
    segs = [(s.start, s.end) for s in ov]
    check("重叠区正确（3-5）", segs == [(3.0, 5.0)], segs)

    # 无重叠时应为空，不能报错
    ann2 = Annotation()
    ann2[Segment(0, 5), "A"] = "A"
    ann2[Segment(6, 9), "B"] = "B"
    check("无重叠返回空", list(ann2.get_overlap()) == [])
    return True


def test_merge_spans():
    print("[3] 跨块重叠区收敛")
    check("相邻重叠合并", q._merge_spans([(0, 10), (5, 15)]) == [(0, 15)])
    check("不相邻保留", q._merge_spans([(0, 10), (20, 30)]) == [(0, 10), (20, 30)])
    check("空输入", q._merge_spans([]) == [])


def _vec(*xs):
    """造归一化向量，省得单测里写 numpy"""
    import math
    n = math.sqrt(sum(x * x for x in xs))
    return [x / n for x in xs]


def test_embed_mapping():
    """跨块声纹映射：这层原先完全没覆盖，分块丢说话人的 bug 就是从这里漏过去的"""
    print("[4] 跨块声纹标签映射")

    # 两人声纹正交：A=(1,0) B=(0,1)
    A, B = _vec(1, 0), _vec(0, 1)
    global_cents = {"G0": A, "G1": B}

    m = q.map_labels_by_embedding({"S0": A, "S1": B}, global_cents)
    check("同人正确认领", m == {"S0": "G0", "S1": "G1"}, m)

    m = q.map_labels_by_embedding({"S1": B, "S0": A}, global_cents)
    check("顺序无关", m == {"S1": "G1", "S0": "G0"}, m)

    # 全新的人（与两人都不像）不该被硬塞给已有标签。
    # 三维空间里 C 与 A、B 都接近正交，相似度 ~0，远低于阈值。
    C = _vec(0, 0, 1)
    m = q.map_labels_by_embedding({"S2": C}, {"G0": _vec(1, 0, 0), "G1": _vec(0, 1, 0)})
    check("陌生人不匹配已有标签", m == {}, m)

    # 较弱的候选排在前面，最相似的候选仍应独占全局标签。
    m = q.map_labels_by_embedding({"S1": _vec(1, -0.2), "S0": A}, global_cents)
    check("只由相似度最高的候选认领", m == {"S0": "G0"}, m)

    # 阈值高于实际相似度时不该认领（A 与 A 相似度 1.0，阈值 1.01 时全拒）
    m = q.map_labels_by_embedding({"S0": A}, global_cents, threshold=1.01)
    check("阈值可调", m == {}, m)


def test_time_mapping():
    """时间投票兜底：块边界切在换人处时它会投错，只作声纹不可用时的后备"""
    print("[5] 跨块时间投票映射（兜底）")

    prev = [(17000, 18500, "G0"), (18500, 20000, "G1")]
    raw = [(17000, 18400, "S0"), (18600, 20000, "S1")]
    m = q.map_labels_by_time(raw, prev, 17000, 20000)
    check("各自对上", m == {"S0": "G0", "S1": "G1"}, m)

    raw = [(20000, 21000, "S0")]
    m = q.map_labels_by_time(raw, prev, 17000, 20000)
    check("窗口外不映射", m == {}, m)

    raw = [(17000, 17100, "S0")]
    m = q.map_labels_by_time(raw, prev, 17000, 20000, min_overlap_ms=500)
    check("重合不足拒映射", m == {}, m)

    prev2 = [(17000, 20000, "G0")]
    raw2 = [(17000, 18400, "S0"), (18400, 20000, "S1")]
    m = q.map_labels_by_time(raw2, prev2, 17000, 20000)
    check("只由重合最长的候选认领", m == {"S1": "G0"}, m)


def test_global_centroids():
    print("[6] 全局标签声纹质心")
    A, B = _vec(1, 0), _vec(0, 1)
    pool = {"G0": [A, B], "G1": [B]}
    c = q._global_label_centroids(pool, {"G0", "G1"})
    check("两标签都产出", set(c) == {"G0", "G1"}, c)
    check("质心是归一化均值", np.allclose(c["G0"], _vec(1, 1)) and np.allclose(c["G1"], B), c)
    c = q._global_label_centroids(pool, {"G0"})
    check("只取指定标签", set(c) == {"G0"}, c)
    check("空池不报错", q._global_label_centroids({}, {"G0"}) == {})


def main():
    fails.clear()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_spans()
    checked_api = test_overlap_api()
    test_merge_spans()
    test_embed_mapping()
    test_time_mapping()
    test_global_centroids()
    print()
    if fails:
        print(f"FAILED ({len(fails)}): {', '.join(fails)}")
        return 1
    print("ALL PASS" if checked_api else "已执行项通过，SKIP pyannote.core API 对照")
    return 0


if __name__ == "__main__":
    sys.exit(main())
