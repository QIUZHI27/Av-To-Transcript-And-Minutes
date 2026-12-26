#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v2.5 升级项单测：VAD 自动选择、字幕硬切与阅读速度、RTTM、会议发言概览。

这些函数的共同点是"改错了不会崩，只会悄悄产出坏结果"：
  · VAD 后端选错 → 分离质量下降，但流程照跑、退出码 0
  · 字幕没做硬切 → 一行几十字的字幕，播放器不报错
  · 阅读速度没补 → 字幕闪一下，肉眼要盯才能发现
  · RTTM 字段错位 → dscore 读进去报格式错，或静默按错的说话人算
所以每条都配一个能被观察到的断言，而不是只验"函数能跑"。

跑法：python skills/funasr-transcribe/scripts/test_v25_upgrade_units.py
零重依赖：只用 numpy + 标准库（vad 可用性靠临时目录模拟，不加载任何模型）。
"""
from types import ModuleType
from unittest.mock import patch
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import qwen_asr as q  # noqa: E402

# 用户级技能的主管线与测试同目录，仓库版位于 skills/ 的上一级。
PIPELINE_DIR = HERE if (HERE / "av_to_transcript_and_minutes.py").is_file() else HERE.parent.parent.parent
sys.path.insert(0, str(PIPELINE_DIR))
import av_to_transcript_and_minutes as av  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {name} {detail if not cond else ''}")
    if not cond:
        fails.append(name)


def test_vad_resolution():
    print("[1] VAD 后端自动选择")
    with tempfile.TemporaryDirectory(prefix="firered_vad_") as td, \
            patch.object(q, "FIRERED_VAD_DIR", Path(td)), \
            patch.dict(sys.modules, {"fireredvad": ModuleType("fireredvad")}):
        check("无权重时分离链路回落 fsmn", q.resolve_vad_backend("auto", True) == "fsmn")
        check("无权重时分段链路回落 fsmn", q.resolve_vad_backend("auto") == "fsmn")
        (Path(td) / "model.pth.tar").write_bytes(b"stub")
        check("权重和包齐备时可用", q.vad_backend_available("firered"))
        check("分离链路保留 fsmn", q.resolve_vad_backend("auto", True) == "fsmn")
        check("分段链路选 firered", q.resolve_vad_backend("auto") == "firered")
        check("显式 fsmn 不被改写", q.resolve_vad_backend("fsmn") == "fsmn")
        sys.modules["fireredvad"] = None
        check("缺包时即使有权重也回落", not q.vad_backend_available("firered")
              and q.resolve_vad_backend("auto") == "fsmn")
        check("显式指定不被改写", q.resolve_vad_backend("firered", True) == "firered")


def test_hard_cut():
    print("[2] 字幕超长硬切兜底")
    long_no_punct = "这是一段完全没有标点符号的识别结果用来验证硬切兜底是否真的把每一条都压在上限之内"
    pieces = q.split_sentences(long_no_punct, 12)
    check("无标点长句被切成多条", len(pieces) > 1, len(pieces))
    check("每条都不超过上限", all(len(p[2]) <= 12 for p in pieces),
          [len(p[2]) for p in pieces])
    # 拼接后必须一字不丢：切分是实现细节，不许改文案
    check("拼接后与原文一致", "".join(p[2] for p in pieces) == long_no_punct)

    # 有软标点时优先在标点处切，不把词劈开
    soft = "第一句话，第二句话，第三句话，第四句话，第五句话，第六句话"
    ps = q.split_sentences(soft, 8)
    check("软标点优先且每句不超限", len(ps) > 1 and all(len(p[2]) <= 8 for p in ps)
          and all(p[2].rstrip().endswith(("，", "。")) for p in ps[:-1]), ps)
    check("软标点切分也不丢字", "".join(p[2] for p in ps) == soft)

    # 上限过小（<8）时不硬切，避免把参数写错变成逐字出条
    tiny = q.split_sentences("一二三四五六七八九十", 2)
    check("上限过小时保留整句", tiny == [(0, 10, "一二三四五六七八九十")], tiny)


def test_reading_speed():
    print("[3] 字幕阅读速度与最小时长")
    subs = [{"start_ms": 0, "end_ms": 1000,
             "text": "一二三四五六七八九十一二三四五六七八九十"}]
    q.enforce_reading_speed(subs, min_dur_ms=700, max_cps=20.0)
    # 20 字 / 20 字每秒 = 1.0s，刚好等于原始时长，不该被改动
    check("速度达标时不改动", subs[0]["end_ms"] == 1000, subs[0]["end_ms"])

    subs2 = [{"start_ms": 0, "end_ms": 500,
              "text": "一二三四五六七八九十一二三四五六七八九十"}]
    q.enforce_reading_speed(subs2, min_dur_ms=700, max_cps=20.0)
    check("字数要求优先于最小时长", subs2[0]["end_ms"] == 1000, subs2[0]["end_ms"])

    subs3 = [{"start_ms": 0, "end_ms": 300, "text": "好"},
             {"start_ms": 500, "end_ms": 900, "text": "行"}]
    q.enforce_reading_speed(subs3, min_dur_ms=700, max_cps=12.0)
    check("不越过下一条起点", subs3[0]["end_ms"] <= subs3[1]["start_ms"], subs3[0])
    check("最小时长对短句生效", subs3[1]["end_ms"] - subs3[1]["start_ms"] >= 700, subs3[1])

    # max_cps=0：只做最小时长兜底，不按字数拉长（给"我就要原始时长"的用法留出口）
    subs4 = [{"start_ms": 0, "end_ms": 500,
              "text": "一二三四五六七八九十一二三四五六七八九十"}]
    q.enforce_reading_speed(subs4, min_dur_ms=700, max_cps=0)
    check("cps=0 时只补最小时长", subs4[0]["end_ms"] == 700, subs4[0]["end_ms"])

    check("空列表不炸", q.enforce_reading_speed([], 700, 12.0) == [])


def test_rttm():
    print("[4] RTTM 输出")
    rows = [{"spk": 0, "spk_name": None, "start_ms": 1000, "end_ms": 2500},
            {"spk": 1, "spk_name": "张 三", "start_ms": 2500, "end_ms": 4000},
            {"spk": None, "spk_name": None, "start_ms": 4000, "end_ms": 5000}]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "out.rttm"
        n = q.write_rttm(rows, p, uri="demo")
        text = p.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    check("无说话人标签的段被跳过", n == 2 and len(lines) == 2, (n, len(lines)))
    check("两条 RTTM 的时间、列序、默认标签和空格替换", [line.split() for line in lines] == [
        "SPEAKER demo 1 1.000 1.500 <NA> <NA> spk0 <NA> <NA>".split(),
        "SPEAKER demo 1 2.500 1.500 <NA> <NA> 张_三 <NA> <NA>".split(),
    ], lines)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "empty.rttm"
        n0 = q.write_rttm([], p, uri="x")
        check("空列表返回 0 行", n0 == 0 and p.read_text(encoding="utf-8") == "")


def test_pipeline_helpers():
    print("[5] 主管线：VAD 解析、发言概览、RTTM")
    check("加载当前副本的主管线", Path(av.__file__).resolve().parent == PIPELINE_DIR, av.__file__)
    with tempfile.TemporaryDirectory() as td, patch.object(av, "FIRERED_VAD_DIR", Path(td)):
        check("管线无权重时回落 fsmn", av.resolve_vad_arg("auto", diarize=True) == "fsmn")
        check("管线显式值直传", av.resolve_vad_arg("firered", diarize=True) == "firered")
        check("管线 None 也解析成具体值", av.resolve_vad_arg(None, diarize=False) == "fsmn")
        (Path(td) / "model.pth.tar").touch()
        check("管线有权重时按用途选择", av.resolve_vad_arg("auto", diarize=False) == "firered"
              and av.resolve_vad_arg("auto", diarize=True) == "fsmn")

    payload = {"lines": [
        {"spk": 0, "spk_name": "张三", "start_ms": 0, "end_ms": 60000, "text": "第一段"},
        {"spk": 1, "spk_name": "李四", "start_ms": 60000, "end_ms": 90000, "text": "第二段"},
        {"spk": 1, "spk_name": "李四", "start_ms": 90000, "end_ms": 120000, "text": "第三段"},
    ], "overlaps": [{"start_ms": 100000, "end_ms": 105000}]}
    summary = av.speaker_summary(payload)
    check("发言概览含两人", "张三" in summary and "李四" in summary, summary)
    # 张三 60s、李四 30+30=60s -> 各占 50%；占比按累计发言时长算，不按段数
    check("占比按累计时长算", summary.count("占 50%") == 2, summary)
    check("重叠区间被统计", "重叠语音" in summary and "1 处" in summary, summary)

    uneven = {"lines": [
        {"spk": 0, "spk_name": None, "start_ms": 0, "end_ms": 90000, "text": "长"},
        {"spk": 1, "spk_name": None, "start_ms": 90000, "end_ms": 100000, "text": "短"},
    ]}
    s2 = av.speaker_summary(uneven)
    check("时长悬殊时占比不同", "占 90%" in s2 and "占 10%" in s2, s2)

    single = {"lines": [{"spk": 0, "spk_name": None, "start_ms": 0, "end_ms": 1000, "text": "嗯"}]}
    check("单人素材不出概览", av.speaker_summary(single) == "")

    md = av.meeting_md(payload, "demo")
    # 业务规则：原文只放发言本体，统计块不进成稿（2026-12-07 用户裁决）
    check("原文不含发言概览", "发言概览" not in md and "占比" not in md, md[:120])
    check("原文首行是发言本体", md.split("\n\n")[1].startswith("[00:00] 张三："), md[:160])
    check("原文保留时间戳与说话人", "[01:00] 李四：第二段" in md, md[-200:])

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.rttm"
        n = av.write_rttm(payload["lines"], p, "demo")
        rows = [line.split() for line in p.read_text(encoding="utf-8").splitlines()]
        check("管线 RTTM 逐行保留时间与发言人", n == 3 and len(rows) == 3
              and all(len(row) == 10 for row in rows)
              and [(row[3], row[4], row[7]) for row in rows] == [
                  ("0.000", "60.000", "张三"), ("60.000", "30.000", "李四"),
                  ("90.000", "30.000", "李四")], rows)


def test_conf_mark():
    """低置信度标记：低于阈值行尾加【待校对】，高于/缺字段/关闭时不加。
    标记只改会议原文渲染，不进缓存键——改阈值不该触发重转。"""
    print("[6] 会议原文低置信度标记")
    payload = {"lines": [
        {"spk": 0, "start_ms": 0, "end_ms": 1000, "text": "清晰段", "confidence": 0.95},
        {"spk": 0, "start_ms": 1000, "end_ms": 2000, "text": "含糊段", "confidence": 0.4},
        {"spk": 1, "start_ms": 2000, "end_ms": 3000, "text": "旧缓存段"},  # 旧缓存无 confidence
    ]}
    md = av.meeting_md(payload, "demo", low_conf=0.6)
    check("低置信度段被标记", "含糊段　【待校对】" in md, md[-200:])
    check("高置信度段不标记", "清晰段　【待校对】" not in md and "清晰段" in md, md)
    check("旧缓存段保留且只有低置信度段标记", "旧缓存段" in md and md.count("【待校对】") == 1, md)
    md2 = av.meeting_md(payload, "demo", low_conf=None)
    check("关闭阈值只移除标记", md2 == md.replace("　【待校对】", ""), md2)


def test_partial_batches():
    """断点续跑 partial：批结果落盘/复用/清除；素材内容或批计划任一变化即失效。
    这里只测纯逻辑（存取与指纹），真实续跑行为靠端到端冒烟。"""
    print("[7] 分批转写断点续跑 partial")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "audio.wav"
        src.write_bytes(b"A" * 4096)
        plan = {"units": [[0, 60000], [60000, 120000]], "batch_size": 8, "engine": "test"}
        ps = q.PartialBatches(src, plan)
        check("未完成批返回 None", ps.load_done(0) is None)
        ps.save_batch(0, [{"transcription": "第一批"}])
        check("已完成批可复用", ps.load_done(0) == [{"transcription": "第一批"}])
        check("其他批仍为 None", ps.load_done(1) is None)
        # 重启语义：新建句柄（模拟重跑进程）仍能读到
        ps2 = q.PartialBatches(src, plan)
        check("重跑加载已完成批", ps2.load_done(0) == [{"transcription": "第一批"}])
        # 批计划变化 → 旧 partial 失效（分批方式变了，批号对不上）
        ps3 = q.PartialBatches(src, {**plan, "batch_size": 4})
        check("批计划变化后失效", ps3.load_done(0) is None)
        # 素材内容变化 → 失效（防止换素材误复用）
        src.write_bytes(b"B" * 4096)
        ps4 = q.PartialBatches(src, plan)
        check("素材内容变化后失效", ps4.load_done(0) is None)
        ps2.clear()
        check("清除后文件不存在", not ps2.path.exists())


def main():
    fails.clear()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_vad_resolution()
    test_hard_cut()
    test_reading_speed()
    test_rttm()
    test_pipeline_helpers()
    test_conf_mark()
    test_partial_batches()
    print()
    if fails:
        print(f"FAILED ({len(fails)}): {', '.join(fails)}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
