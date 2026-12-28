# 自测: qwen_asr.py 的纯函数逻辑(切句/时间戳映射/SRT格式/碎段合并/字幕细分)
# 运行: python scripts/test_qwen_asr_units.py
import sys, os
from unittest.mock import patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qwen_asr import (split_sentences, char_times, fmt_srt_ts, merge_by_speaker,
                      subtitle_units, PUNCT, apply_replace, build_matcher,
                      aed_ts_usable, aed_aligns_from, align_batch,
                      merge_short_segments, split_long_segments, absorb_tiny_clusters)
import numpy as np

fails = []

def check(name, cond, detail=""):
    if cond:
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name} {detail}")
        fails.append(name)

print("[1] split_sentences 标点切句 + plain 索引")
r = split_sentences("开放时间，早上九点至下午五点。谢谢。", 28)
check("切出 2 句", len(r) == 2, f"got {len(r)}: {r}")
check("句1文本", r[0][2] == "开放时间，早上九点至下午五点。", f"got {r[0][2]!r}")
check("句1 plain 区间", r[0][0] == 0 and r[0][1] == 13, f"got {r[0][:2]}")
check("句2 plain 起点", r[1][0] == 13, f"got {r[1][0]}")
# 无标点整段
r2 = split_sentences("你好世界", 28)
check("无标点=单句", len(r2) == 1 and r2[0][:2] == (0, 4), f"got {r2}")
# 超长句按软标点细分
long_text = "第一段内容" * 5 + "，" + "第二段内容" * 5 + "。"
r3 = split_sentences(long_text, 28)
check("超长句切开且不丢字", len(r3) >= 2 and "".join(x[2] for x in r3) == long_text, r3)
# 标点开头
r4 = split_sentences("。你好。", 28)
check("前置标点不产生空句", len(r4) == 1 and r4[0][2] == "你好。", f"got {r4}")

print("[2] char_times 映射(tokens 数=字符数 / 不匹配兜底)")
ts = [[100, 200], [200, 300], [300, 400], [400, 500]]
ct = char_times("你好世界", ["你", "好", "世", "界"], ts, base_ms=1000, fallback_start=0, fallback_end=5000)
check("4 字符 4 时间戳", ct == [(1100, 1200), (1200, 1300), (1300, 1400), (1400, 1500)], f"got {ct}")
ct2 = char_times("你好，世界", ["你", "好", "世", "界"], ts, base_ms=0, fallback_start=0, fallback_end=4000)
check("标点跳过", len(ct2) == 4 and ct2[0] == (100, 200), f"got {ct2}")
ct3 = char_times("你好世界", ["你", "好"], [[100, 200], [200, 300]], 0, 0, 4000)
check("不匹配兜底均分", len(ct3) == 4 and ct3[0][0] == 0 and ct3[-1][1] == 4000, f"got {ct3}")

print("[3] fmt_srt_ts")
check("零", fmt_srt_ts(0) == "00:00:00,000", fmt_srt_ts(0))
check("1h2m3s456ms", fmt_srt_ts(3723456) == "01:02:03,456", fmt_srt_ts(3723456))
check("负数钳零", fmt_srt_ts(-5) == "00:00:00,000", fmt_srt_ts(-5))

print("[4] merge_by_speaker 相邻同人合并")
segs = [[0, 1000], [1200, 2000], [2500, 3000], [5000, 6000]]
labels = [0, 0, 1, 0]
m = merge_by_speaker(segs, labels, 800)
check("0/0 合并,1 独立,尾 0 独立", len(m) == 3 and m[0]["end_ms"] == 2000 and m[1]["spk"] == 1, f"got {m}")
m2 = merge_by_speaker(segs, labels, 0)
check("gap=0 不合并", len(m2) == 4, f"got {len(m2)}")
m3 = merge_by_speaker([[0, 1000], [1000, 2000]], [0, 0], 0)
check("gap=0 紧邻同人也合", len(m3) == 1, f"got {len(m3)}")

print("[5] subtitle_units 字幕细分(含对齐数据)")
units = [{"start_ms": 0, "end_ms": 4000, "text": "你好世界。再见。", "spk": 0, "spk_name": "张三"}]
aligns = [{"tokens": ["你", "好", "世", "界", "再", "见"], "ts": [[100, 300], [300, 500], [500, 700], [700, 900], [2500, 2700], [2700, 2900]]}]
subs = subtitle_units(units, aligns, 28, min_dur=0, max_cps=0)   # 关掉阅读速度补足，验原始边界
check("切 2 条字幕", len(subs) == 2, f"got {subs}")
check("条1边界贴字级时间戳", subs[0]["start_ms"] == 100 and subs[0]["end_ms"] == 900, f"got {subs[0]}")
check("条2边界", subs[1]["start_ms"] == 2500 and subs[1]["end_ms"] == 2900, f"got {subs[1]}")
check("说话人带名", subs[0]["spk_name"] == "张三", f"got {subs[0]}")
# 默认档：短短语 400ms 不够读，必须被补到最小时长（这条钉住 v2.5 的阅读速度行为）
subs_speed = subtitle_units(units, aligns, 28)
check("默认档补足最小时长", subs_speed[1]["end_ms"] - subs_speed[1]["start_ms"] >= 700,
      f"got {subs_speed[1]}")
check("补时长不改文案与起点", subs_speed[1]["start_ms"] == 2500
      and subs_speed[1]["text"] == "再见。", f"got {subs_speed[1]}")
subs2 = subtitle_units(units, None, 28)
check("无对齐=整段一条", len(subs2) == 1 and subs2[0]["start_ms"] == 0, f"got {subs2}")
# 相邻重叠收敛
units_ov = [{"start_ms": 0, "end_ms": 3000, "text": "第一句。第二句。", "spk": None}]
al_ov = [{"tokens": ["第", "一", "句", "第", "二", "句"], "ts": [[0, 1000], [1000, 1200], [1200, 1400], [1300, 1500], [1500, 1700], [1700, 1900]]}]
subs3 = subtitle_units(units_ov, al_ov, 28)
check("重叠收敛且不丢字幕", [s["text"] for s in subs3] == ["第一句。", "第二句。"]
      and 0 <= subs3[0]["start_ms"] < subs3[0]["end_ms"] <= subs3[1]["start_ms"]
      < subs3[1]["end_ms"] <= 3000, subs3)

print("[6] 专名纠错 matcher")
mm = build_matcher({"开饭时间": "开放时间"}, fuzzy=False)
check("确定性替换", apply_replace("开饭时间早上九点", mm) == "开放时间早上九点", apply_replace("开饭时间早上九点", mm))
check("无 matcher 原样", apply_replace("开饭时间", None) == "开饭时间")
mm2 = build_matcher({}, fuzzy=False)
check("空词典=None", mm2 is None)

print("[7] AED 原生时间戳可用性判定")
# 判据是 token 拼接等于文本，不是个数相等；逐个 token 与文本字符对齐
txt8 = "开放时间，早上九点。"
ts8 = [(c, 0.1 * i, 0.1 * (i + 1)) for i, c in enumerate(c for c in txt8 if c not in PUNCT)]
check("补标点后仍可用", aed_ts_usable([{"timestamp": ts8, "transcription": txt8}]) is True)
check("时间戳缺失=不可用", aed_ts_usable([{"timestamp": None, "transcription": "大家好"}]) is False)
check("内容不符=不可用", aed_ts_usable([{"timestamp": ts8[:2], "transcription": "大家好"}]) is False)
# 多字符 token：AED 把连续英文当一个 token（tiktok 1 个时间戳对 6 个字符）
ts_multi = [("叫", 0.0, 0.2), ("tiktok", 0.2, 0.8), ("嘛", 0.8, 1.0)]
check("多字符 token 可用", aed_ts_usable([{"timestamp": ts_multi, "transcription": "叫tiktok嘛"}]) is True)
ct = char_times("叫tiktok嘛", ["叫", "tiktok", "嘛"], [[0, 200], [200, 800], [800, 1000]], 0, 0, 1000)
check("多字符 token 按时间均分", len(ct) == 8 and ct[1] == (200, 300) and ct[6] == (700, 800), f"got {ct}")
al = aed_aligns_from([{"timestamp": [("开", 0.1, 0.25), ("放", 0.25, 0.4)], "transcription": "开放"}])
check("秒->毫秒换算", al[0]["ts"] == [[100, 250], [250, 400]] and al[0]["tokens"] == ["开", "放"], f"got {al}")


class _BoomModel:
    """模拟 fa-zh 对某条文本抛 sentence_postprocess 的 ValueError"""
    def __init__(self):
        self.seen = []

    def generate(self, input, data_type):
        wavs, texts = input
        self.seen.extend(texts)
        if any("炸" in t for t in texts):
            raise ValueError("time_stamp is missing a retained token timestamp")
        return [{"text": " ".join(t), "timestamp": [[0, 100]] * len(t)} for t in texts]


class _EchoModel:
    """记录收到哪些文本，用于断言空文本没进模型"""
    def __init__(self):
        self.seen = []

    def generate(self, input, data_type):
        wavs, texts = input
        self.seen.extend(texts)
        return [{"text": " ".join(t), "timestamp": [[0, 100]] * len(t)} for t in texts]


print("[7b] align_batch 空文本与单条失败隔离")
# 90 分钟真实素材实测：AED 返回短列表后缺失段补成空文本，送进 fa-zh 必抛
# ValueError 并中断整批，整份素材无字幕。空文本必须在入口拦掉。
_echo = _EchoModel()
with patch("qwen_asr.audio_array", side_effect=lambda path: path):
    _mixed = align_batch(_echo, ["a.wav", "b.wav", "c.wav"], ["你好", "", "世界"])
check("空文本不送模型", _echo.seen == ["你好", "世界"], f"got {_echo.seen}")
check("空文本回填空 ts", _mixed[1] == {"tokens": [], "ts": []}, f"got {_mixed[1]}")
check("有文本段保留对齐", len(_mixed[0]["ts"]) == 2 and len(_mixed[2]["ts"]) == 2, f"got {_mixed}")
# 单条失败只影响该条：坏条退空 ts 走跨度均分，其它条照常产出
_model = _BoomModel()
with patch("qwen_asr.audio_array", side_effect=lambda path: path):
    _boom = align_batch(_model, ["a.wav", "b.wav", "c.wav"], ["你好", "炸了", "世界"])
check("坏条确实送进模型并继续处理后续条目", _model.seen == ["你好", "炸了", "世界"], _model.seen)
check("坏条不中断整批", _boom[1] == {"tokens": [], "ts": []}, f"got {_boom[1]}")
check("好条仍按序产出对齐", _boom == _mixed and _boom[0]["tokens"] == list("你好")
      and _boom[2]["tokens"] == list("世界"), _boom)
check("返回条数与输入等长", len(_boom) == 3, f"got {len(_boom)}")

print("[8] merge_short_segments 碎段并入邻近段")
ms1 = merge_short_segments([[0, 2000], [2200, 2500], [5000, 6000]], 400, 500)
check("碎段并入前段", ms1 == [(0, 2500), (5000, 6000)], f"got {ms1}")
ms2 = merge_short_segments([[0, 300], [500, 2000]], 400, 500)
check("首段过短并入次段", ms2 == [(0, 2000)], f"got {ms2}")
ms3 = merge_short_segments([[0, 2000], [5000, 5300]], 400, 500)
check("远距碎段保留", ms3 == [(0, 2000), (5000, 5300)], f"got {ms3}")
check("min_seg=0 关闭", merge_short_segments([[0, 100], [200, 300]], 0, 500) == [(0, 100), (200, 300)])

print("[9] split_long_segments 超长段等分")
sl1 = split_long_segments([[0, 130000]], 60000)
check("130s 等分为连续 3 段", sl1 == [(0, 43333), (43333, 86667), (86667, 130000)], sl1)
check("每段<=60s", all(e - s <= 60001 for s, e in sl1), f"got {sl1}")
sl2 = split_long_segments([[0, 30000]], 60000)
check("短段不动", sl2 == [(0, 30000)], f"got {sl2}")
check("max=0 关闭", split_long_segments([[0, 999999]], 0) == [(0, 999999)])

print("[10] merge_by_speaker 块长上限")
mb = merge_by_speaker([[0, 12000], [12000, 24000]], [0, 0], 800, max_ms=20000)
check("超上限强制断块", len(mb) == 2, f"got {mb}")
mb2 = merge_by_speaker([[0, 8000], [8000, 16000]], [0, 0], 800, max_ms=20000)
check("未超上限正常合并", len(mb2) == 1, f"got {mb2}")
mb3 = merge_by_speaker([[0, 12000], [12000, 24000]], [0, 0], 800)
check("默认上限 60s 不拆", len(mb3) == 1, f"got {mb3}")

print("[11] absorb_tiny_clusters 小簇吸收")
emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.99, 0.1]])  # 段2 与簇0 最相似
segs_t = [[0, 10000], [10000, 20000], [20000, 20500]]
out = absorb_tiny_clusters(emb, np.array([0, 1, 2]), segs_t)
check("小簇并入最相似大簇", out.tolist() == [0, 1, 0], f"got {out.tolist()}")
out2 = absorb_tiny_clusters(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0, 1]),
                            [[0, 10000], [10000, 20000]])
check("全为大簇不吸收", out2.tolist() == [0, 1], f"got {out2.tolist()}")
out3 = absorb_tiny_clusters(emb, np.array([0, 0, 0]), segs_t)
check("单簇直接返回", out3.tolist() == [0, 0, 0], f"got {out3.tolist()}")
# 长素材场景：小簇绝对时长已超 5s 但占比极低，仍应被视为假说话人吸收
# （90 分钟云端实测聚出 18 簇、实际 5 人，12 个假簇时长 9-40s，旧判据全部漏掉）
emb_long = np.array([[1.0, 0.0], [0.0, 1.0], [0.98, 0.2]])
segs_long = [[0, 600000], [600000, 1200000], [1200000, 1210000]]  # 第三簇仅 10s / 1210s
out4 = absorb_tiny_clusters(emb_long, np.array([0, 1, 2]), segs_long)
check("占比过低的小簇被吸收", out4.tolist()[2] == 0, f"got {out4.tolist()}")
# 两个簇都占比够大时都保留
out5 = absorb_tiny_clusters(emb_long, np.array([0, 1, 0]), segs_long)
check("占比达标的大簇保留", len(set(out5.tolist())) == 2, f"got {out5.tolist()}")

print("[12] ensure_libsndfile_readable 容器兜底")
import shutil, subprocess as sp, tempfile
from pathlib import Path as _P
import soundfile as sf
from qwen_asr import ensure_libsndfile_readable
aac_checked = False
tmpd = _P(tempfile.mkdtemp(prefix="asr_fmt_test_"))
try:
    wav = tmpd / "t.wav"
    sf.write(str(wav), np.zeros(1600, dtype="float32"), 16000)
    check("wav 可读原样返回", ensure_libsndfile_readable(str(wav), log=lambda m: None) == str(wav))
    if shutil.which("ffmpeg"):
        encoders = sp.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", check=True, timeout=30)
        if any(line.split()[1:2] == ["aac"] for line in encoders.stdout.splitlines()):
            m4a = tmpd / "t.m4a"
            r = sp.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "aac", str(m4a)],
                       capture_output=True, timeout=30)
            aac_checked = True
            check("AAC 编码成功且有产物", r.returncode == 0 and m4a.is_file()
                  and m4a.stat().st_size > 0, r.stderr[-400:])
            if r.returncode == 0 and m4a.is_file():
                try:
                    sf.info(str(m4a))
                except RuntimeError:
                    native = False
                else:
                    native = True
                out = ensure_libsndfile_readable(str(m4a), log=lambda m: None, tmp_dir=tmpd)
                if native:
                    check("m4a 原生可读则原样返回", out == str(m4a), f"out={out!r}")
                else:
                    check("m4a 转出可读单声道 16k wav", bool(out) and _P(out).parent == tmpd
                          and _P(out).suffix == ".wav" and sf.info(out).frames > 0
                          and sf.info(out).samplerate == 16000 and sf.info(out).channels == 1, out)
        else:
            print("  SKIP ffmpeg 无 aac 编码器")
    else:
        print("  SKIP 无 ffmpeg")
finally:
    shutil.rmtree(tmpd, ignore_errors=True)

print("[13] merge_replace_dict 词典合并")
from qwen_asr import merge_replace_dict
tmpd2 = _P(tempfile.mkdtemp(prefix="asr_dict_test_"))
try:
    d = tmpd2 / "replace_dict.txt"
    d.write_text("# 注释保留\n小蜜=>小米\n旧词=>旧值\n", encoding="utf-8")
    n = merge_replace_dict(str(d), {"小蜜": "小米", "开饭时间": "开放时间"})
    txt = d.read_text(encoding="utf-8")
    check("返回合并条数", n == 2, f"n={n}")
    check("已有键在位", "小蜜=>小米" in txt and "旧词=>旧值" in txt)
    check("新增键追加", "开饭时间=>开放时间" in txt)
    check("注释行保留", "# 注释保留" in txt)
    merge_replace_dict(str(d), {"旧词": "新值"})
    txt2 = d.read_text(encoding="utf-8")
    check("同键新值覆盖", "旧词=>新值" in txt2 and "旧词=>旧值" not in txt2)
finally:
    shutil.rmtree(tmpd2, ignore_errors=True)

print("[14] 字幕格式 SRT / VTT")
from qwen_asr import write_srt, write_vtt, fmt_vtt_ts, fmt_srt_ts
_SUBS = [
    {"start_ms": 0, "end_ms": 6646, "text": "第一句。", "spk": "0", "spk_name": "张三"},
    {"start_ms": 7000, "end_ms": 3725000, "text": "第二句。", "spk": "1", "spk_name": "李四"},
]
_tmpd3 = _P(tempfile.mkdtemp(prefix="asr_sub_test_"))
try:
    _srt = _tmpd3 / "a.srt"
    _vtt = _tmpd3 / "a.vtt"
    write_srt(_SUBS, _srt, use_speaker=True)
    write_vtt(_SUBS, _vtt, use_speaker=True)
    st = _srt.read_text(encoding="utf-8")
    vt = _vtt.read_text(encoding="utf-8")

    check("SRT 毫秒用逗号", "00:00:06,646" in st, st.splitlines()[:3])
    check("SRT 序号从 1 起", st.startswith("1\n"), st[:10])
    check("SRT 带说话人标签", "[张三] 第一句。" in st)
    check("SRT 空行分隔 cue", "\n\n2\n" in st)

    check("VTT 首行是 WEBVTT", vt.startswith("WEBVTT\n"), repr(vt[:20]))
    check("VTT 毫秒用点号", "00:00:06.646" in vt, vt.splitlines()[:4])
    check("VTT 不含逗号毫秒", "00:00:06,646" not in vt)
    check("VTT 带说话人标签", "[李四] 第二句。" in vt)
    # 超过 1 小时的时间戳不能错位（整数除法是最容易写错的地方）
    check("跨小时时间戳", "01:02:05.000" in vt, vt.splitlines()[:8])

    check("fmt_srt_ts 千分位", fmt_srt_ts(3725000) == "01:02:05,000", fmt_srt_ts(3725000))
    check("fmt_vtt_ts 点号", fmt_vtt_ts(3725000) == "01:02:05.000", fmt_vtt_ts(3725000))
    check("负值钳零", fmt_srt_ts(-5) == "00:00:00,000", fmt_srt_ts(-5))
finally:
    shutil.rmtree(_tmpd3, ignore_errors=True)

print("[短插话] 时间、语言、双路复听和否定意见保护")
from overlap_review import short_pairs, short_edit, separator_weights, resolve_conflicts, _transfer_candidate

lead = dict(spk=0, start_ms=0, end_ms=4000, text="请把所有记录打印出来。", language="Chinese")
reply = dict(spk=1, start_ms=1500, end_ms=2000, text="打印。", language="Chinese", confidence=.99)
intervals = [(1500, 2000)]
check("只复听短句", short_pairs([lead, reply], intervals) == [(1, 0, lead["text"])])
check("空结果仍可复听", short_pairs([lead, dict(reply, text="", language=None)], intervals) == [(1, 0, lead["text"])])
for label, update in (("同人", dict(spk=0)), ("静音", dict(silent=True)), ("非中文", dict(language="English")),
                      ("已有校对", dict(review_text="已处理")), ("超过 8 字", dict(text="甲乙丙丁戊己庚辛壬")),
                      ("超时长", dict(end_ms=4001)), ("极短噪声", dict(end_ms=1600))):
    check(label + "不改", not short_pairs([lead, dict(reply, **update)], intervals))
check("无重叠不改", not short_pairs([lead, reply], [(0, 1500)]))
check("三人同时发言不改", not short_pairs([lead, reply, dict(lead, spk=2)], intervals))


def retry(old, text, second=None, context=lead["text"], confidence=.999, original=.99):
    def pinyin(s):
        return [dict(火="huo", 货="huo", 再="zai", 在="zai").get(c, c) for c in s]
    return short_edit(dict(reply, text=old, confidence=original), context,
                      dict(transcription=text, confidence=confidence),
                      dict(transcription=second or text, confidence=confidence), pinyin)


check("确认串音后恢复短应答", retry("打印。", "收到。") == "收到。")
check("同音串音", retry("在装。", "对。", context="请检查后再装箱。") == "对。")
check("主讲人提问与回答共用单字", retry("安排好。", "能。", context="安排好以后能过来吗？") == "能。")
check("有时间轴的空白段", retry("", "好。") == "好。")
check("上文支持同音修正", retry("先别发火。", "先别发火。", "先别发货。", "这批货已准备好") == "先别发货。")
check("两遍一致也可修正同音字", retry("先别发火。", "先别发货。", context="这批货已准备好") == "先别发货。")
check("低置信错字且保留否定", retry("不谦。", "不行。", original=.82) == "不行。")
for label, args in (
        ("改成肯定", ("不同意。", "同意。", None, "大家都不同意。")),
        ("改成否定", ("同意。", "不同意。", None, "我们同意。")),
        ("抹掉反对", ("我反对。", "好。", None, "我反对。")),
        ("抹掉否决", ("否决。", "收到。", None, "已经否决。")),
        ("空白推断反对", ("", "我反对。")),
        ("无上下文依据", ("先别发火。", "先别发火。", "先别发货。")),
        ("改变非同音字", ("先别发火。", "先别发火。", "先别发车。", "车辆已齐")),
        ("两次复听不同", ("打印。", "收到。", "走了。")),
        ("主讲人原句", ("打印。", "记录。")),
        ("已识别清晰", ("收到。", "知道。")),
        ("无有效文字", ("打印。", "……"))):
    check(label + "拒绝", retry(*args) is None)
check("低置信度复听不改", retry("打印。", "好。", confidence=.7) is None)
check("非有限置信度不改", retry("打印。", "好。", confidence=float("nan")) is None)
try:
    separator_weights(__file__)
except ValueError:
    check("无效权重拒绝", True)
else:
    check("无效权重拒绝", False)

conflict = dict(reply, text="还可以。")
vote = dict(transcription="不可以。", confidence=.999)
alternatives = []
check("两次复听的否定与肯定冲突时保留候选",
      short_edit(conflict, lead["text"], vote, vote, list, alternatives) is None
      and alternatives == ["不可以。"])


def broken_confirmation(i):
    raise RuntimeError("test failure")


for label, confirm in (
        ("未开启", None), ("异常", broken_confirmation),
        ("结果不一致", lambda i: dict(text="可以", confidence=1)),
        ("置信度不足", lambda i: dict(text="不可以", confidence=.4)),
        ("独立证据吻合", lambda i: dict(text="不可以", confidence=.99))):
    current, edits, stats = dict(conflict), {}, {}
    resolve_conflicts([current], {0: alternatives[0]}, edits, stats, confirm)
    if label == "独立证据吻合":
        check("独立核对原声后恢复否定", edits == {0: "不可以。"} and stats["confirmed"] == 1
              and "review_conflict" not in current)
    else:
        check(label + "时保留两种读法和时间戳", not edits and current["text"] == "还可以。"
              and current["review_conflict"] == "不可以。" and stats["unresolved_ms"] == [1500])
        if label == "异常":
            check("独立复核异常留痕", stats.get("aed_fallback") == "RuntimeError")
edits = {}
resolve_conflicts([dict(reply, text="不同意。")], {0: "同意。"}, edits, {},
                  lambda i: dict(text="同意", confidence=1))
check("独立复核也不能把原反对意见改成同意", not edits)

primary = dict(lead, text="今天先核对清单，我反对。原先准备的奖品全部退掉。")
crosstalk = dict(reply, text="我原先准备的。")
resp = dict(transcription="我反对。", confidence=.999)
want = ("我反对。", "今天先核对清单，原先准备的奖品全部退掉。")
check("只处理完整分句的错位", _transfer_candidate(crosstalk, primary, resp, resp) == want)
for other in (dict(primary, text="今天我反对。原先准备的奖品全部退掉。"),
              dict(primary, text="今天先核对清单，我反对。原先准备的奖品我反对。"),
              dict(primary, text="今天先核对清单，我反对。其他奖品全部退掉。"),
              dict(primary, review_text="已校对")):
    check("边界、唯一性、串音或既有校对不符时不调换",
          _transfer_candidate(crosstalk, other, resp, resp) is None)
check("禁止覆盖明确异议", _transfer_candidate(dict(crosstalk, text="不退原先准备的。"),
                                      primary, resp, resp) is None)
for answer, body, okay in (("我反对", "今天先核对清单原先准备的奖品全部退掉", True),
                           ("我反对", "今天先核对清单原先准备的奖品全退掉", False),
                           ("我赞成", "今天先核对清单原先准备的奖品全部退掉", False)):
    votes = [dict(text=t, confidence=.99) for t in (answer, body)]
    changes, stats = {}, {}
    resolve_conflicts([dict(primary), dict(crosstalk)], {1: want[0]}, changes, stats,
                      lambda i, clips: votes, {1: (0, want[1], [])})
    check("两路核对均吻合才同时更新归属", changes == ({1: want[0], 0: want[1]} if okay else {}))
    check("核对不一致要保留复核位置", bool(stats.get("unresolved_ms")) != okay)

print("[短句] 词首、极短词与分人碎段的证据边界")
from overlap_review import (_aed_votes, _empty_candidate, _onset_candidate, _one_syllable,
                            _syllable_vote, isolated_candidates, speaker_agrees)


def heard(text, confidence=.99):
    return dict(transcription=text, confidence=confidence)


def turn(spk, text, start, end):
    return dict(spk=spk, text=text, language="Chinese" if text else None,
                confidence=.99, start_ms=start, end_ms=end)


def sounds(text):
    return [{"行": "xing", "性": "xing", "格": "ge", "到": "dao", "道": "dao"}.get(c, c)
            for c in text]


# 真实 API 传回 text，错读为 transcription 会使得所有独立确认静默失效。
check("FireRed 原生字段", _aed_votes(lambda i, clips: [dict(text="照常")], 2, [1])[0]["transcription"] == "照常")
for bad in (None, [], [heard("照常")], [dict(text="照常")] * 2):
    try:
        _aed_votes(lambda i, clips: bad, 2, [1])
    except ValueError:
        check("拒收空结果、错字段与错数量", True)
    else:
        check("拒收空结果、错字段与错数量", False)

first = dict(turn(0, "约到啦。", 1000, 1700), confidence=.94)
other = turn(1, "把资料放回服务台。", 0, 1120)
match = heard("知道啦。")
check("首音受盖，可疑的第二字同音", _onset_candidate(first, other, match, match, sounds))
for sample, alt, ctx, vote in [
    (dict(first, text="约定啦。"), match, other, match),
    (dict(first, text="约到啦。"), heard("知道了。"), other, heard("知道了。")),
    (dict(first, text="不去啦。"), heard("想去啦。"), other, heard("想去啦。")),
    (dict(first, text="三点啦。"), heard("两点啦。"), other, heard("两点啦。")),
    (first, match, dict(other, text="知道啦。"), match),
    (first, match, dict(other, end_ms=999), match),
    (first, match, other, heard("知道啦。", .97)),
    (first, match, other, heard("想到了。")),
]:
    check("拒绝词尾、表决、数字、串音或复核不一致", not _onset_candidate(sample, ctx, vote, alt, sounds))

empty = turn(0, "", 500, 880)
check("空片段可进入无提示复听", _empty_candidate(empty, "今天", heard("好。"), heard("好的。", .8)))
for s, t, u in [(empty, "好", "好的"), (empty, "好", "好吧"), (empty, "不", "不"),
                (empty, "今", "今"), (dict(empty, text="嗯"), "对", "对"),
                (dict(empty, end_ms=1000), "对", "对")]:
    check("不能把已识别内容、上文或否定当单字补入", not _empty_candidate(s, "今天", heard(t), heard(u)))

peak = [.06] * 4 + [1.] * 24 + [.06] * 3 + [0.] * 9
check("两种有效边界", _one_syllable(peak) == [(0, 31*160), (4*160, 28*160)])
for rms in ([], [0.] * 40, [1.] * 40, [float("nan")] + peak, [1.] * 12 + [0.] * 5 + peak, peak[:-9]):
    check("空输入、双峰、非有限值和无尾静音不能裁成单字", not _one_syllable(rms))
four = [heard("行。")] * 4
check("四次同字才可纠正误拆", _syllable_vote("性格", four, sounds))
for old, votes in (("性格", four[:-1]), ("性格", four[:3] + [heard("性格")]),
                   ("性格", [heard("行", .9)] + four[:3]), ("性格", four[:3] + [heard("行", .1)]),
                   ("性格", [heard("请")] * 4), ("性格", [heard("不")] * 4),
                   ("不行", four), ("性别", four), ("知道了", four)):
    check("真双音、冲突、弱证据和否定不改", not _syllable_vote(old, votes, sounds))

split = [turn(1, "我不。", 1000, 1405), turn(0, "", 1405, 1540),
         turn(1, "同意。", 1540, 1692), turn(0, "", 1692, 2013)]
check("同一发言人碎片两侧取样", isolated_candidates(split, [])[1] == [([0, 2], (1000, 2013), (1000, 1692))])
for rows, spans in [
    (split, [(1100, 1200)]), (split, [(1692, 1700)]),
    ([*split, turn(0, "继续。", 2200, 2800)], []),
    ([*split, turn(2, "稍等。", 2600, 3100)], []),
    ([dict(split[0], confidence=.8), *split[1:]], []),
    ([dict(split[0], review_text="已改"), *split[1:]], []),
    ([split[0], dict(split[1], text="好。", language="Chinese"), *split[2:]], []),
    ([split[0], dict(split[1], start_ms=1350), *split[2:]], []),
]:
    check("真实对话、重叠、第三人、已有校对或低置信不换人", not isolated_candidates(rows, spans)[1])

vec = np.array([[1., 0.]] * 3 + [[0., 1.]] * 5)
check("两个模型与两个切片支持同一人", speaker_agrees([vec, vec], 3, 3))
for sample in ([vec], [vec, vec[:-1]], [vec, vec*0], [vec, vec*np.nan]):
    check("模型缺失、丢行与无效向量不换人", not speaker_agrees(sample, 3, 3))
for ix, value in [(-1, [1., 0.]), (-2, [2**-.5, 2**-.5]), (0, [0., 1.])]:
    bad = vec.copy()
    bad[ix] = value
    check("任一模型对切片或参考身份存疑时不换人", not speaker_agrees([vec, bad], 3, 3))
check("独立参考不足不换人", not speaker_agrees([vec[1:], vec[1:]], 2, 3))

print("[短句] 上下文复听与双轨交接")
from overlap_review import (_edge_run, _handoffs, _joint_run, _reply_candidates, _reply_vote)


def tones(text):
    return [{"货": "huo4", "火": "huo3", "单": "dan1", "蛋": "dan4", "或": "huo4",
             "店": "dian4", "点": "dian3"}.get(c, c) for c in text]


lead = turn(0, "下午这批货直接装车。", 0, 3000)
reply = turn(1, "先别发火！", 3800, 4900)
check("不同主题的末字近音也能进入复听",
      _reply_candidates([turn(0, "这笔订单先交给客服处理。", 0, 3000),
                         turn(1, "请先下蛋。", 3800, 4900)], [], tones) == [(0, 1, "单")])
check("独立上下文按时间选相邻两人", _reply_candidates([reply, lead], [], tones) == [(1, 0, "货")])
for rows, spans in (
        ([lead, reply], [(100, 500)]), ([lead, dict(reply, spk=0)], []),
        ([lead, dict(reply, start_ms=3399)], []), ([lead, dict(reply, start_ms=4600, end_ms=5700)], []),
        ([lead, turn(2, "等等。", 3100, 3500), reply], []), ([lead, dict(reply, language="English")], []),
        ([lead, dict(reply, text="先别发货。")], []), ([lead, dict(reply, confidence=float("nan"))], []),
        ([dict(lead, text="这批货或者明天再走。"), reply], []),
        ([dict(lead, text="这批货要注意防火。"), reply], []),
        ([dict(lead, review_text="其他。"), reply], []), ([lead, dict(reply, raw_text="其他。")], [])):
    check("不猜测多解、跨人、重叠和已编辑片段", not _reply_candidates(rows, spans, tones))

joint = "下午这批货直接装车先别发货"
stamps = [[c, j*.3, j*.3+.25] for j, c in enumerate(joint[:-4])]
stamps += [[c, 3.8+j*.25, 4.0+j*.25] for j, c in enumerate(joint[-4:])]
aed = dict(text=joint, confidence=.99, timestamp=stamps)
votes = [heard(joint), heard("先别发货。")]
check("联合原音、短句复听、独立引擎和时间戳全吻合才改字，标点保留",
      _reply_vote(lead, reply, "货", votes, aed) == "先别发货！")
for proposed, second in (
        ([heard(joint[:-1]+"火"), votes[1]], aed), ([heard(joint[1:]), votes[1]], aed),
        ([votes[0], heard("先别发火。")], aed), ([votes[0], heard("可以发货。")], aed),
        ([votes[0], heard("先别发货。", .8)], aed), (votes, dict(aed, text=joint[:-1]+"火")),
        (votes, dict(aed, confidence=.9)), (votes, dict(aed, timestamp=[])),
        (votes, dict(aed, timestamp=stamps[:-1]+[["货", 4.6, 5.9]])),
        (votes, dict(aed, timestamp=stamps[:-1]+[["货", 1., 1.1]]))):
    check("真反例、语义冲突、弱票和错误时戳保留原字", _reply_vote(lead, reply, "货", proposed, second) is None)

from overlap_review import _ending_candidates, _glide_conflict, _glide_vote, _particle_vote


def ending_sounds(text):
    return [{"一": "yi", "也": "ye", "夜": "ye", "耶": "ye", "好": "hao", "熬": "ao",
             "来": "lai", "拉": "la", "了": "le"}.get(c, c) for c in text]


brief = turn(1, "听清了。", 2700, 3600)
check("短答首音可重叠，尾音必须独立",
      list(_ending_candidates([brief, lead], [(2700, 3060)])) == [(0, 360)])
for rows, spans in (
        ([lead, brief], [(3200, 3500)]), ([lead, dict(brief, spk=0)], []),
        ([lead, dict(brief, review_text="已核过")], []), ([dict(lead, review_spk=1), brief], []),
        ([lead, dict(brief, raw_text="清洗前。")], []), ([lead, dict(brief, confidence=float("nan"))], []),
        ([lead, dict(brief, text="不发了。")], []), ([lead, dict(brief, text="同意了。")], []),
        ([lead, brief, turn(0, "补充。", 3800, 4600)], []),
        ([lead, brief, turn(2, "再等。", 4500, 5300)], []),
        ([turn(0, "旧句。", -500, 2800), lead, brief], [])):
    check("尾音重叠、连读、已编辑、否定和归属不清时跳过", not list(_ending_candidates(rows, spans)))

check("等候类滑音与逗号后韵尾重读须有独立分歧",
      _glide_conflict("请等一", "请等也", ending_sounds)
      and _glide_conflict("听好，熬夜", "听好耶", ending_sounds))
for original, alternative in (
        ("星期一", "星期也"), ("再加一", "再加耶"), ("先减一", "先减也"), ("请拨一", "请拨也"),
        ("请等一", "请等一"), ("请等一", "先等也"), ("听好，明夜", "听好耶"),
        ("听好，熬夜", "听好亿"), ("不要也", "不要耶"), ("请等一", "")):
    check("不删除有效数词、否定、不同主干或独立发声", not _glide_conflict(original, alternative, ending_sounds))

core = heard("请等。")
joint_votes = [heard("请等也。"), core, core]
check("整段及两个切点交叉验证", _glide_vote("请等一", "请等也", joint_votes, [core, core]))
for first, second in ((joint_votes[:2], [core, core]), (joint_votes, [core]),
                      ([heard("请等一。"), core, core], [core, core]),
                      ([heard("请等亿。"), core, core], [core, core]),
                      (joint_votes, [core, heard("请等。", .8)]),
                      (joint_votes, [heard("请等一。"), core])):
    check("整句稳定、第三种解释或边界不稳时不删", not _glide_vote("请等一", "请等也", first, second))

syllables = [heard("啦啦啦！"), heard("啦啦啦。"), heard("啊。"), heard("啊啊啊。")]
single = [heard("来", .9), heard("来", .78), heard("啊", .4), heard("啊啊啊", .8)]
check("单次声韵与重复听辨都通过", _particle_vote(syllables, single, ending_sounds))
for first, second in (
        (syllables, [heard("了", .5), heard("了", .22), *single[2:]]),
        (syllables, [heard("了"), heard("了"), *single[2:]]),
        (syllables, [heard("拉"), *single[1:]]), (syllables, [heard("来", .55), *single[1:]]),
        (syllables, [*single[:2], heard("呃"), single[-1]]),
        ([heard("了了了。"), *syllables[1:]], single),
        (syllables[:3], single), (syllables, [])):
    check("重复片段不能推翻单次听辨的反证", not _particle_vote(first, second, ending_sounds))

touch = turn(1, "知道。", 3000, 3700)
check("紧接与微交叠可复核", _handoffs([lead, touch], []) == [3000]
      and _handoffs([lead, dict(touch, start_ms=2900)], [(2900, 3000)]) == [2950])
fragmented = [lead, turn(1, "", 3000, 3050), turn(0, "", 3050, 3100), dict(touch, start_ms=3100)]
check("只合看交接附近的双人空碎片", _handoffs(fragmented, []) == [3000]
      and _handoffs([lead, touch, turn(0, "", 3050, 3110)], [(3050, 3110)]) == [3080])
for rows, spans in (([lead, dict(touch, start_ms=3001)], []), ([lead, dict(touch, spk=0)], []),
                    ([lead, touch], [(1000, 2000)]), ([lead, touch, turn(2, "好", 3300, 3850)], []),
                    (fragmented+[turn(2, "", 3010, 3050)], []), (fragmented+[turn(0, "", 3240, 3290)], []),
                    ([lead, touch, turn(0, "好", 3010, 3050)], []), ([lead, touch], [(3010, 3030), (3040, 3050)]),
                    ([lead, dict(touch, start_ms=2600)], [(2600, 3000)]), ([lead, dict(touch, silent=True)], [])):
    check("有间隔、第三人、已有明显交叠、同人或静音不改边界", not _handoffs(rows, spans))


def activity(a, b):
    return [a <= ms <= b for ms in range(-300, 301, 10)]


both = [activity(-150, 160), activity(-120, 110)]
check("只取两次分离共同支持的连续时段", _joint_run(both) == (-125, 115))
for masks in (both[:1], [both[0], activity(0, 150)], [activity(-40, 40)]*2,
              [both[0], activity(-150, -10)], [[True]*61]*2, [[False]*61]*2,
              [both[0], [v and j != 30 for j, v in enumerate(both[1])]]):
    check("单次命中、偏离交接、擦边或断续证据不补", _joint_run(masks) is None)

core = [activity(-90, 90), activity(-80, 100)]
edges = [activity(-130, 140), activity(-120, 150)]
check("弱声边缘不能自行扩大区间", _edge_run(core, edges) == (-85, 95))
split_mask = [v and not 34 <= j <= 37 for j, v in enumerate(activity(-90, 140))]
check("短帧连续支持时可核实长帧中暂时变弱的音节",
      _joint_run([split_mask]*2) is None and _edge_run([split_mask]*2, edges) == (-95, 145))
for broad, fine in ((core, []), (core, [None, edges[0]]), (core, [activity(-90, 140), edges[0]]),
                    (core, [activity(-300, 140)]*2), ([activity(-50, 50)]*2, edges),
                    (core, [activity(-190, 200)]*2), (core, [activity(-160, -20)]*2),
                    (core, [[v and not 32 <= j <= 35 for j, v in enumerate(mask)] for mask in edges])):
    check("拒绝孤立短帧、边界不一致、大段空洞和缺失证据", _edge_run(broad, fine) is None)

from overlap_review import _check_owners, _spoken_during_reply
pending = [([3], 0, (60, 70), (61, 68)), ([5, 7], 1, (80, 90), (82, 88))]
references = {1: [(0, 10), (10, 20), (20, 30)], 0: [(30, 40), (40, 50), (50, 60)]}
features = np.array([[0., 1.]]*3 + [[1., 0.]]*3 + [[0., 1.]]*2 + [[1., 0.]]*2)
calls = []


def embed(spans):
    calls.append(spans)
    return features, features


check("跨两次候选复用参考声纹且按各自方向复核",
      _check_owners(pending, references, embed) == {(3,): 1, (5, 7): 0} and len(calls) == 1
      and calls[0] == references[1] + references[0] + [*pending[0][2:], *pending[1][2:]])
check("无候选不加载模型", _check_owners([], references, None) == {})
try:
    _check_owners(pending, references, lambda spans: [features, features[:-1]])
except ValueError:
    check("声纹缺段不允许下标错位", True)
else:
    check("声纹缺段不允许下标错位", False)

echo = turn(1, "我不同意。", 1800, 2600)
long_turn = turn(0, "我们马上执行，我不同意，请大家准备材料。", 0, 4500)
vote = heard("我不同意。")
check("默认不删同一句异议", not _transfer_candidate(echo, long_turn, vote, vote))
check("双路全文复核候选始终保留短句",
      _transfer_candidate(echo, long_turn, vote, vote, duplicate=True)
      == ("我不同意。", "我们马上执行，请大家准备材料。"))
for s, lead in [(dict(echo, confidence=.8), long_turn),
                (echo, dict(long_turn, text="我们马上执行，我不同意。")),
                (echo, dict(long_turn, text="我们马上执行，我不同意，请大家准备材料，我不同意。")),
                (echo, dict(long_turn, text="我们马上执行，我不同意取消，请大家准备材料。")),
                (echo, dict(long_turn, review_text="其他校对"))]:
    check("不足以判定重复归属", not _transfer_candidate(s, lead, vote, vote, duplicate=True))
times = [("继", 1.5, 1.8), ("续", 1.8, 2.1), ("发", 2.1, 2.4), ("言", 2.4, 2.7)]
check("两人确实同时发音", _spoken_during_reply(dict(text="继续发言", timestamp=times), 1800, 2600))
for ts in (None, [], times[:-1], times[::-1], [("继", 0, float("nan")), *times[1:]]):
    check("缺时间证据不能删重复", not _spoken_during_reply(dict(text="继续发言", timestamp=ts), 1800, 2600))
check("邻近时刻不能冒充同时发音",
      not _spoken_during_reply(dict(text="继续发言", timestamp=times), 2650, 3450))

from overlap_review import review_isolated

print("[短句] 近邻长句后整段错分的短答")
anchors = [turn(i % 2, "明天请大家按时参加例会。", 4000*i, 4000*i + 3200) for i in range(6)]
reply = turn(1, "我有建议。", 24000, 25000)
sample = [*anchors, reply]
check("连续同标签的独立短答保留完整与核心两种切面",
      isolated_candidates(sample, [])[1] == [([6], (24000, 25000), (24100, 24900))])
for rows, spans in [
    (sample, [(22200, 22300)]), (sample, [(24900, 25100)]),
    ([*anchors, dict(reply, spk=0)], []), ([*anchors, dict(reply, confidence=.94)], []),
    ([*anchors, dict(reply, review_spk=0)], []), ([*anchors, dict(reply, start_ms=24750, end_ms=25800)], []),
    ([*anchors, turn(1, "", 23600, 23640), reply], []), ([*sample, turn(2, "请讲。", 26000, 27000)], []),
]:
    check("交叠、弱证据、非近邻、不同人或已有复核不进入换人候选", not isolated_candidates(rows, spans)[1])


def whole_turn_review(rows, qwen, aed, vectors):
    stats = {}
    texts, owners = review_isolated(
        rows, [], np.zeros(25000 * 16, dtype=np.float32), "cuda:0",
        lambda batch: [qwen] if len(batch) == 1 and batch[0][1] == "" else [],
        lambda i, clips: [aed], lambda spans: vectors, stats)
    return texts, owners, stats["speaker_edits"]


same = heard("我有建议。")
independent = dict(text="我有建议", confidence=.99)
# 锚点按说话人 0 和 1 分组，末两行是短答的完整段和核心段。
strong = np.array([[1., 0.]] * 3 + [[0., 1.]] * 3 + [[1., 0.]] * 2)
uncertain = strong.copy()
uncertain[-1] = [0., 1.]
check("两种解码和两套声纹均核实后仅改归属",
      whole_turn_review(sample, same, independent, [strong, strong]) == ({}, {6: 0}, 1))
for rows, first, second, vectors in [
    (sample, heard("我没有建议。"), independent, None),
    (sample, same, dict(independent, confidence=.94), None),
    (sample, same, dict(independent, text="我有意见"), None),
    (sample[1:], same, independent, None),
    (sample, same, independent, [strong, uncertain]),
]:
    check("任一解码冲突、证据弱、锚点不足或核心声纹有疑问均不换人",
          whole_turn_review(rows, first, second, vectors) == ({}, {}, 0))

print("[短句] 句中单音和首音复听")
from overlap_review import (_interior_candidates, _interior_vote, _echo_onset,
                            _syllable_groups, _single_vote)

anchor = turn(0, "先检查明天的课程安排。", 0, 4000)
speaker = turn(1, "我会通知各位同学。", 6000, 8500)
weak = dict(turn(1, "", 1700, 1920), confidence=.75)
two = [anchor, speaker]
tiny = [anchor, weak, speaker]
check("双人中文长句可查缺行", list(_interior_candidates(two, [(6300, 6600)])) == [(0, None, 1)])
check("短空行原地校对", list(_interior_candidates(tiny, [(1700, 1920)])) == [(0, 1, 1)])
for rows, spans in [
    (two, []), (two, [(1000, 1200)]), ([anchor, dict(speaker, silent=True)], [(1000, 1200)]),
    ([anchor, dict(weak, text="不"), speaker], [(1700, 1920)]),
    ([anchor, dict(weak, text="yes", confidence=.92), speaker], [(1700, 1920)]),
    (tiny, [(1400, 1950)]), (tiny + [turn(2, "发言。", 10000, 11000)], [(1700, 1920)]),
    ([dict(anchor, confidence=.8), weak, speaker], [(1700, 1920)]),
]:
    check("无双人依据、多人、超界、低置信主讲与已有文字不增补",
          not list(_interior_candidates(rows, spans)))

yes = [heard("嗯。"), heard("嗯")]
check("两种窗口及独立引擎支持同一字", _interior_vote(anchor["text"], yes, yes) == "嗯。")
for primary, other in [(yes, []), (yes, [heard("噢"), heard("嗯")]), (yes, [heard("嗯", .1)]*2),
                       ([heard("嗯"), heard("嗨")], yes), ([heard("嗯", .3)]*2, yes),
                       *[([heard(s)]*2, [heard(s)]*2) for s in ("不", "六", "查", "同意", "", "oh")]]:
    check("语义、串音、分歧与弱证据不得补录", _interior_vote(anchor["text"], primary, other) is None)

weak_word = turn(1, "性。", 4900, 5160)
split_word = [anchor, weak_word, turn(0, "", 5160, 5290), turn(1, "", 5290, 5400)]
check("复听包含空碎段的完整单音", list(_syllable_groups(split_word, [])) == [(anchor, 1, 4900, 5400)])
for rows, spans in [(split_word, [(4950, 5090)]), (split_word+[speaker, turn(2, "啊", 9600, 9970)], []),
                    ([anchor, dict(weak_word, text="不"), *split_word[2:]], []),
                    ([anchor, dict(weak_word, end_ms=5400, language="English", text="go")], [])]:
    check("重叠、第三人、否定与可靠外语不改", not list(_syllable_groups(rows, spans)))
joint = heard("先检查明天的课程安排行")
plain = heard("行")
check("原段与上下文同音字校对", _single_vote(anchor["text"], "性", [joint, plain, plain],
                                      [joint, plain], sounds) == "行。")
for old, primary, other in [("好", [joint, plain, plain], [joint, plain]),
                            ("性", [joint, plain, plain], [joint, heard("停")]),
                            ("性", [joint, plain, heard("在")], [joint, plain])]:
    check("不同音、独立引擎不支持或提示改变答案不改",
          _single_vote(anchor["text"], old, primary, other, sounds) is None)

def onset(first, new, second, finals):
    return _echo_onset(first, "继续。", [heard(new)]*2, second, lambda s: finals)


retry_votes = [heard("点一下。")]*2
check("两种裁剪的首音和韵调一致才修订",
      onset("剪开吧。", "点开吧", [heard("点开吧")]*2, ["ian3"]*2) == "点开吧。")
for first, new, second, finals in [
    ("剪一下。", "点一下", retry_votes, ["ian3"]*2),
    ("剪开吧。", "点开吧", [heard("点开吧")]*2, ["ian3", "ian4"]),
    ("剪开吧。", "点开吧", [heard("剪开吧")]*2, ["ian3"]*2),
    ("剪开吧。", "点开吧", [heard("点开吧", .3)]*2, ["ian3"]*2),
    ("别开门。", "先开门", [heard("先开门")]*2, ["ie2"]*2),
]:
    check("数字、声调、独立片段冲突和表态保护", onset(first, new, second, finals) == first)

print()
if fails:
    print(f"FAILED: {len(fails)} 项 -> {fails}")
    sys.exit(1)
print("ALL PASS" if aac_checked else "已执行项通过，SKIP AAC 容器对照")
