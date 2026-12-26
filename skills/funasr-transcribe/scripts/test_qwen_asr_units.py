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

print()
if fails:
    print(f"FAILED: {len(fails)} 项 -> {fails}")
    sys.exit(1)
print("ALL PASS" if aac_checked else "已执行项通过，SKIP AAC 容器对照")
