# -*- coding: utf-8 -*-
"""cloud 引擎离线单测：百炼三通道的纯逻辑与解析（全程 mock，零网络零 API 花费）。

运行：python scripts/test_cloud_units.py
覆盖：_cloud_hotword_vocab 即时词表 / cloud_post 退避重试 / _cloud_message_seg 解析与字级
      时间戳展开 / _cloud_omni_seg 请求体与文本提取 / cloud_transcribe_batch 保序与后处理链 /
      load_dashscope_key 取值优先级与无密钥友好退出 / 整文件词级归属与截断保护。
"""
import os
import sys
import tempfile
import types
import shutil
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qwen_asr
from qwen_asr import (_cloud_hotword_vocab, _cloud_message_seg, _cloud_omni_seg,
                      cloud_transcribe_batch, load_dashscope_key,
                      cloud_word_items, assign_words_to_units, whole_file_coverage_ok,
                      cloud_transcribe_whole_file, drop_trailing_pseudo_stop)

fails = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name} {detail}")
        fails.append(name)


print("[1] _cloud_hotword_vocab 即时词表")
v = _cloud_hotword_vocab("示例公司,柯桥、面料")
check("逗号/顿号分拆", v == {"示例公司": 4, "柯桥": 4, "面料": 4}, v)
check("权重固定 4", all(w == 4 for w in v.values()), v)
check("空串=None", _cloud_hotword_vocab("") is None)
check("None=None", _cloud_hotword_vocab(None) is None)
check("空白词剔除", _cloud_hotword_vocab(" 甲 , ,乙 ") == {"甲": 4, "乙": 4})
big = ",".join(f"词{i}" for i in range(60))
v2 = _cloud_hotword_vocab(big, log=lambda m: None)
check("上限 50 保留前 50 条", v2 == {f"词{i}": 4 for i in range(50)}, len(v2))

print("[2] cloud_post 退避重试（mock requests）")


class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        return self._payload


class _ReqModule(types.ModuleType):
    """伪 requests：post 按预设序列返回响应或抛异常，记录调用次数"""
    class RequestException(Exception):
        pass

    def __init__(self, seq):
        super().__init__("requests")
        self.seq = list(seq)
        self.calls = 0
        self.delays = []

    def post(self, url, headers=None, json=None, timeout=None):
        item = self.seq[min(self.calls, len(self.seq) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


def _with_requests(seq):
    fake = _ReqModule(seq)
    old = (sys.modules.get("requests"), qwen_asr.time)
    qwen_asr.time = types.SimpleNamespace(sleep=fake.delays.append)
    sys.modules["requests"] = fake
    return fake, old


def _restore_requests(old):
    old, qwen_asr.time = old
    if old is None:
        sys.modules.pop("requests", None)
    else:
        sys.modules["requests"] = old


NetErr = _ReqModule.RequestException
ok = {"choices": [{"message": {"content": "好"}}]}

fake, old = _with_requests([_Resp(200, ok)])
try:
    j = qwen_asr.cloud_post("http://x", {}, {"a": 1}, log=lambda m: None)
    check("200 直返 json", j == ok and fake.calls == 1, (j, fake.calls))
finally:
    _restore_requests(old)

fake, old = _with_requests([_Resp(429, text="busy"), _Resp(200, ok)])
try:
    j = qwen_asr.cloud_post("http://x", {}, {}, log=lambda m: None)
    check("429 退避后成功", j == ok and fake.calls == 2 and fake.delays == [3], fake.delays)
finally:
    _restore_requests(old)

fake, old = _with_requests([_Resp(500, text="boom")] * 5)
try:
    try:
        qwen_asr.cloud_post("http://x", {}, {}, retries=2, log=lambda m: None)
        check("5xx 重试耗尽退出", False)
    except SystemExit as e:
        check("5xx 重试耗尽退出", "HTTP 500" in str(e) and fake.calls == 3
              and fake.delays == [3, 7.5], (str(e), fake.calls, fake.delays))
finally:
    _restore_requests(old)

fake, old = _with_requests([NetErr("conn reset"), _Resp(200, ok)])
try:
    j = qwen_asr.cloud_post("http://x", {}, {}, log=lambda m: None)
    check("网络异常重试后成功", j == ok and fake.calls == 2, (j, fake.calls))
finally:
    _restore_requests(old)

fake, old = _with_requests([NetErr("conn reset")] * 5)
try:
    try:
        qwen_asr.cloud_post("http://x", {}, {}, retries=1, log=lambda m: None)
        check("网络异常耗尽退出", False)
    except SystemExit as e:
        check("网络异常耗尽退出", "网络失败" in str(e) and fake.calls == 2
              and fake.delays == [3], (str(e), fake.calls, fake.delays))
finally:
    _restore_requests(old)

print("[3] _cloud_message_seg 解析与字级时间戳（mock dashscope SDK）")


class _RecRes:
    def __init__(self, status_code=200, sents=None, message=""):
        self.status_code = status_code
        self._sents = sents or []
        self.message = message

    def get_sentence(self):
        return self._sents


def _install_fake_dashscope(res):
    dash = types.ModuleType("dashscope")
    dash.api_key = None
    audio = types.ModuleType("dashscope.audio")
    asr = types.ModuleType("dashscope.audio.asr")
    captured = {}

    class Recognition:
        def __init__(self, **kw):
            captured.update(kw)

        def call(self, path):
            captured["path"] = path
            return res

    asr.Recognition = Recognition
    dash.audio = audio
    audio.asr = asr
    mods = {"dashscope": dash, "dashscope.audio": audio, "dashscope.audio.asr": asr}
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    return captured, saved


def _restore_saved(saved):
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


sents = [
    {"text": "开放时间，",
     "words": [{"text": "开放", "begin_time": 0, "end_time": 400},
               {"text": "时间", "begin_time": 400, "end_time": 800}]},
    {"text": "早上九点。",
     "words": [{"text": "早上", "begin_time": 800, "end_time": 1200},
               {"text": "九点", "begin_time": 1200, "end_time": 1600}]},
]
cap, saved = _install_fake_dashscope(_RecRes(sents=sents))
try:
    txt, ts = _cloud_message_seg("dummy.wav", {"key": "sk-x", "hotwords": "示例公司"})
    check("SDK 收到指定音频", cap.get("path") == "dummy.wav", cap.get("path"))
    check("文本拼接", txt == "开放时间，早上九点。", txt)
    check("字级时间戳展开(8 字符)", len(ts) == 8, len(ts))
    check("词内均分", ts[0] == [0, 200] and ts[1] == [200, 400], ts[:2])
    check("末字符时间戳", ts[-1] == [1400, 1600], ts[-1])
    check("热词进 vocabulary", cap.get("vocabulary") == {"示例公司": 4}, cap.get("vocabulary"))
    check("model 走 message 通道", cap.get("model") == qwen_asr.CLOUD_MODELS["message"], cap.get("model"))
    check("sample_rate=16000", cap.get("sample_rate") == 16000, cap.get("sample_rate"))
finally:
    _restore_saved(saved)

cap, saved = _install_fake_dashscope(_RecRes(status_code=400, message="bad"))
try:
    try:
        _cloud_message_seg("d.wav", {"key": "sk"})
        check("非 200 退出", False)
    except SystemExit as e:
        check("非 200 退出", "message 通道失败" in str(e), str(e))
finally:
    _restore_saved(saved)

print("[4] _cloud_omni_seg 请求体与文本提取（mock cloud_post）")

tmpd = tempfile.mkdtemp(prefix="cloud_omni_test_")
try:
    wav = Path(tmpd) / "t.wav"
    wav.write_bytes(b"RIFF....")
    captured = {}

    def fake_post(url, headers, body, **kw):
        captured.update(url=url, headers=headers, body=body)
        return {"choices": [{"message": {"content": " 测试文本 "}}]}

    real_post = qwen_asr.cloud_post
    qwen_asr.cloud_post = fake_post
    try:
        out = _cloud_omni_seg(str(wav), {"key": "sk-y", "hotwords": "热词A", "log": print})
        check("返回去除空白", out == "测试文本", out)
        b = captured["body"]
        check("model=omni", b["model"] == qwen_asr.CLOUD_MODELS["omni"], b["model"])
        check("modalities 限文本", b["modalities"] == ["text"], b.get("modalities"))
        check("reasoning_effort=none", b["reasoning_effort"] == "none")
        check("音频 data URI",
              b["messages"][0]["content"][0]["input_audio"]["data"].startswith("data:;base64,"))
        text_part = b["messages"][0]["content"][-1]["text"]
        check("热词入 prompt", "热词A" in text_part, text_part[:60])
        check("Authorization 头", captured["headers"]["Authorization"] == "Bearer sk-y")
    finally:
        qwen_asr.cloud_post = real_post
finally:
    shutil.rmtree(tmpd, ignore_errors=True)

print("[5] cloud_transcribe_batch 保序与后处理（mock 段级函数）")

saved_ms = qwen_asr._cloud_message_seg
saved_om = qwen_asr._cloud_omni_seg


class _Matcher:
    def apply_text(self, t):
        return (t.replace("x", "X"),)


try:
    qwen_asr._cloud_message_seg = lambda p, ctx: (f"文{p}", [[0, 100]])
    qwen_asr._cloud_omni_seg = lambda p, ctx: f"全{p}"

    out = cloud_transcribe_batch(["c", "a", "b"], {"model": "message", "key": "k", "log": lambda m: None})
    check("保留输入次序", [o["transcription"] for o in out] == ["文c", "文a", "文b"], out)
    check("message 带 cloud_words", [o.get("cloud_words") for o in out] == [[[0, 100]]] * 3)

    out2 = cloud_transcribe_batch(["a"], {"model": "omni", "key": "k", "log": lambda m: None})
    check("omni 走独立通道且无 cloud_words", len(out2) == 1
          and out2[0]["transcription"] == "全a" and "cloud_words" not in out2[0], out2)

    out3 = cloud_transcribe_batch(["x"], {"model": "message", "key": "k", "log": lambda m: None},
                                  t2s=lambda s: s + "T", itn=lambda s: s + "I", matcher=_Matcher())
    check("后处理链 t2s→itn→replace", out3[0]["transcription"] == "文XTI", out3[0]["transcription"])
finally:
    qwen_asr._cloud_message_seg = saved_ms
    qwen_asr._cloud_omni_seg = saved_om

print("[6] load_dashscope_key 优先级与无密钥友好退出")

_saved_env = os.environ.pop("DASHSCOPE_API_KEY", None)
try:
    os.environ["DASHSCOPE_API_KEY"] = "sk-env-test"
    check("环境变量优先", load_dashscope_key() == "sk-env-test")
    os.environ.pop("DASHSCOPE_API_KEY", None)

    # 模拟「注册表也没有」：Windows 用伪 winreg；类 Unix 靠 import winreg 失败路径
    fake_reg = types.ModuleType("winreg")
    fake_reg.HKEY_CURRENT_USER = 1

    def _open(*a, **kw):
        raise OSError("not found")

    fake_reg.OpenKey = _open
    old_reg = sys.modules.get("winreg")
    sys.modules["winreg"] = fake_reg
    try:
        try:
            load_dashscope_key()
            check("无密钥友好退出", False)
        except SystemExit as e:
            check("无密钥友好退出", "DASHSCOPE_API_KEY" in str(e), str(e))
    finally:
        if old_reg is None:
            sys.modules.pop("winreg", None)
        else:
            sys.modules["winreg"] = old_reg
finally:
    if _saved_env is not None:
        os.environ["DASHSCOPE_API_KEY"] = _saved_env

print("[7] 整文件模式：词级归属 / 跨说话人切分 / 截断保护")

# 业务规则 1：整文件上传后，云端句子边界与本地说话人边界无关，一个句子常横跨两人，
# 必须降到词级按时间重新归块，否则一句话会被整段判给一个人。
_items = cloud_word_items([
    {"text": "甲乙丙丁",
     "words": [{"text": "丙", "begin_time": 900, "end_time": 1400},
               {"text": "甲", "begin_time": 0, "end_time": 500},
               {"text": "乙", "begin_time": 500, "end_time": 900},
               {"text": "丁", "begin_time": 1400, "end_time": 1800}]},
])
check("word_items 按时间排序", [it["text"] for it in _items] == ["甲", "乙", "丙", "丁"],
      _items)
# 说话人边界 1000ms：甲、乙归块0，丙、丁归块1
_units = [{"start_ms": 0, "end_ms": 1000}, {"start_ms": 1000, "end_ms": 2000}]
_slots = assign_words_to_units(_items, _units)
check("跨说话人句子按词拆开", [_slots[0]["text"], _slots[1]["text"]] == ["甲乙", "丙丁"],
      [_slots[0]["text"], _slots[1]["text"]])
check("块内时间戳相对块起点",
      _slots[1]["ts"] == [[-100, 400], [400, 800]],
      _slots[1]["ts"])

# 业务规则 2：标点单独存在 words.punctuation 里，拼文本时必须带上，否则整份稿子没有标点。
_items2 = cloud_word_items([
    {"text": "好的，走。",
     "words": [{"text": "好的", "begin_time": 0, "end_time": 600, "punctuation": "，"},
               {"text": "走", "begin_time": 600, "end_time": 900, "punctuation": "。"}]},
])
_slots2 = assign_words_to_units(_items2, [{"start_ms": 0, "end_ms": 1000}])
check("标点拼回文本", _slots2[0]["text"] == "好的，走。", _slots2[0]["text"])
check("标点不占时间戳", len(_slots2[0]["ts"]) == 3, len(_slots2[0]["ts"]))

# 业务规则 3：词落在发言块的静音间隙里（与任何块都不重叠）不能丢，归给最近的块。
_items3 = cloud_word_items([
    {"text": "间隙词",
     "words": [{"text": "间隙词", "begin_time": 1200, "end_time": 1600}]},
])
_units3 = [{"start_ms": 0, "end_ms": 1000}, {"start_ms": 2000, "end_ms": 3000}]
_slots3 = assign_words_to_units(_items3, _units3)
check("间隙词归最近块", _slots3[0]["text"] == "间隙词" and _slots3[1]["text"] == "",
      [_slots3[0]["text"], _slots3[1]["text"]])
# 块0 起点 0，词 1200–1600 均分给 3 个字符
check("间隙词时间戳按块起点换算", _slots3[0]["ts"] == [[1200, 1333], [1333, 1466], [1466, 1600]],
      _slots3[0]["ts"])

# 业务规则 4：重叠时归给重叠量最大的块，一条词只记一次。
_items4 = cloud_word_items([
    {"text": "很长一段",
     "words": [{"text": "很长一段", "begin_time": 800, "end_time": 1600}]},
])
_units4 = [{"start_ms": 0, "end_ms": 1000}, {"start_ms": 1000, "end_ms": 2000}]
_slots4 = assign_words_to_units(_items4, _units4)
check("重叠给重叠量大的块", _slots4[1]["text"] == "很长一段" and _slots4[0]["text"] == "",
      [_slots4[0]["text"], _slots4[1]["text"]])

# 业务规则 5：结果覆盖不到音频末尾 80% 判为截断，绝不交半份稿子。
_long = cloud_word_items([
    {"text": "前半",
     "words": [{"text": "前半", "begin_time": 0, "end_time": 50000}]},
])
check("覆盖 50% 判截断", not whole_file_coverage_ok(_long, 100000), "should be False")
check("覆盖 90% 判完整",
      whole_file_coverage_ok(cloud_word_items([
          {"text": "x", "words": [{"text": "x", "begin_time": 0, "end_time": 90000}]}]),
          100000))
check("空结果判不可用", not whole_file_coverage_ok([], 100000))
check("时长为 0 判不可用", not whole_file_coverage_ok(_long, 0))

# 业务规则 6：某句只回 text 不回 words 时整文件模式不可用——那句文本无处安放，
# 宁可回退逐段上传，也不能静默丢句。
_saved_sents = qwen_asr._cloud_message_sentences
try:
    qwen_asr._cloud_message_sentences = lambda p, c: [
        {"text": "有效", "words": [{"text": "有效", "begin_time": 0, "end_time": 900}]},
        {"text": "无词句", "words": []}]
    r = cloud_transcribe_whole_file("x.wav", [{"start_ms": 0, "end_ms": 1000}],
                                    {"key": "k", "model": "message", "log": lambda m: None},
                                    duration_ms=1000)
    check("缺 words 的句回退(None)", r is None, r)

    qwen_asr._cloud_message_sentences = lambda p, c: [
        {"text": "好", "words": [{"text": "好", "begin_time": 0, "end_time": 900}]}]
    r = cloud_transcribe_whole_file("x.wav", [{"start_ms": 0, "end_ms": 1000}],
                                    {"key": "k", "model": "message", "log": lambda m: None},
                                    duration_ms=1000)
    check("正常整文件返回 parsed", r and r[0]["transcription"] == "好", r)
    check("整文件带 cloud_words", r and r[0].get("cloud_words") == [[0, 900]], r)

    # 后处理链必须与逐段路径一致（热词已在上传层，这里验本地三层）
    qwen_asr._cloud_message_sentences = lambda p, c: [
        {"text": "x", "words": [{"text": "x", "begin_time": 0, "end_time": 900}]}]
    r = cloud_transcribe_whole_file(
        "x.wav", [{"start_ms": 0, "end_ms": 1000}],
        {"key": "k", "model": "message", "log": lambda m: None},
        t2s=lambda s: s + "T", itn=lambda s: s + "I", matcher=_Matcher(),
        duration_ms=1000)
    check("整文件后处理链 t2s→itn→replace", len(r) == 1 and r[0]["transcription"] == "XTI", r)
finally:
    qwen_asr._cloud_message_sentences = _saved_sents

print("[8] 块内句子分割（云端 sentence_end 边界）")

# 业务规则：同一人连说十几分钟时块会被 --max-unit 硬切、块内又不再分句，成稿糊成一片。
# 句子层按云端 sentence_end 切，每条自带词的真实绝对时间。
_sents_in = [
    {"text": "第一句。", "sentence_end": True,
     "words": [{"text": "第", "begin_time": 0, "end_time": 300},
               {"text": "一句", "begin_time": 300, "end_time": 800, "punctuation": "。"}]},
    {"text": "第二句。", "sentence_end": True,
     "words": [{"text": "第二句", "begin_time": 2000, "end_time": 2800, "punctuation": "。"}]},
]
_items_s = cloud_word_items(_sents_in)
check("sent_end 只标在末词", [it["sent_end"] for it in _items_s] == [False, True, True], _items_s)
slots_s = assign_words_to_units(_items_s, [{"start_ms": 0, "end_ms": 3000}])
check("块内切出两句", len(slots_s[0]["sents"]) == 2, slots_s[0]["sents"])
check("句子各有自己的绝对时间",
      [(s["start_ms"], s["end_ms"]) for s in slots_s[0]["sents"]] == [(0, 800), (2000, 2800)],
      slots_s[0]["sents"])
check("句子文本带标点",
      [s["text"] for s in slots_s[0]["sents"]] == ["第一句。", "第二句。"], slots_s[0]["sents"])

# 业务规则：说话人切换时，即使云端没给 sent_end 也不能把两人的话并成一句——由
# assign_words_to_units 的块归属保证，跨块天然分开。
_two = cloud_word_items([
    {"text": "甲说", "sentence_end": False,
     "words": [{"text": "甲说", "begin_time": 0, "end_time": 800}]},
    {"text": "乙说。", "sentence_end": True,
     "words": [{"text": "乙说", "begin_time": 1500, "end_time": 2300, "punctuation": "。"}]},
])
_sl = assign_words_to_units(_two, [{"start_ms": 0, "end_ms": 1000},
                                   {"start_ms": 1000, "end_ms": 3000}])
check("跨说话人不合并句子", len(_sl[0]["sents"]) == 1 and len(_sl[1]["sents"]) == 1,
      [len(_sl[0]["sents"]), len(_sl[1]["sents"])])

print("[9] 段边界伪标点防护（逐段上传专用）")

# 业务规则：逐段上传时每段是独立请求，模型看不到下文会把半句硬补「。」。
# 只在「后面还有段 + 全段只有末尾一个句末标点」时摘掉。
check("非末段的半句伪标点被摘", drop_trailing_pseudo_stop("我今天想说的是。", True) == "我今天想说的是")
check("末段保留真句末", drop_trailing_pseudo_stop("我今天想说的是。", False) == "我今天想说的是。")
check("段内已收过句则保留",
      drop_trailing_pseudo_stop("先这样。然后呢。", True) == "先这样。然后呢。")
check("无句末标点原样返回", drop_trailing_pseudo_stop("没有标点", True) == "没有标点")
check("问号感叹号同样处理", drop_trailing_pseudo_stop("真的吗？", True) == "真的吗")
check("只有标点时不摘空", drop_trailing_pseudo_stop("。", True) == "。")
check("英文句点不在 HARD_STOP 内，原样保留",
      drop_trailing_pseudo_stop("I was going to.", True) == "I was going to.")
check("空串不崩", drop_trailing_pseudo_stop("", True) == "")

print("[10] write_unit_wavs 边界钳制（越界段会让云端整批失败）")

# 业务规则：切给云端的每个 wav 都必须 ≥10ms 有效音频。pyannote 会给出越过音频末尾的
# 回合（实测 614.9s 素材出现 614.956–614.973s 的段），越界切片写出 0 帧 wav，
# message 报 NO_VALID_AUDIO_ERROR、omni 报 The audio is empty，一个坏段拖垮整份稿子。
try:
    import numpy as np
    import soundfile as sf
except ModuleNotFoundError as e:
    if e.name not in {"numpy", "soundfile"}:
        raise
    print(f"  SKIP write_unit_wavs 边界测试（缺依赖：{e}）")
    wav_checked = False
else:
    wav_checked = True
    from qwen_asr import write_unit_wavs

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        audio = (np.sin(np.linspace(0, 2 * np.pi * 440, 16000)) * 0.3).astype(np.float32)

        files = write_unit_wavs(audio, [
            {"start_ms": 0, "end_ms": 500},        # 正常段：500ms = 8000 样本
            {"start_ms": 1200, "end_ms": 1500},    # 完全越界（起点已超音频末尾）
            {"start_ms": 990, "end_ms": 1100},     # 尾部部分越界
        ], tdp)

        check("越界段不减少单元数", len(files) == 3, f"{len(files)} 个文件")

        lens = [sf.info(f).frames for f in files]
        check("逐段精确帧数", lens == [8000, 160, 160], lens)

        # 完全越界的那段（起点已超音频末尾）切片为空，垫静音后必须是真静音。
        # 注意不能拿「尾部部分越界」那段做这个断言：990–1100ms 切 1000ms 音频，
        # 还能切出 10ms 真实音频（160 样本），长度刚好达标不触发垫静音，
        # 内容是原音频残余而不是静音——那是正确行为，真实音频优于静音（实测）。
        d1, _ = sf.read(files[1])
        check("完全越界段垫为静音", float(np.abs(d1).max()) == 0.0,
              str(float(np.abs(d1).max())))
        # 尾部部分越界段应当保留真实音频（不是被垫成静音）
        d2, rate = sf.read(files[2])
        check("部分越界段只保留真实尾部", rate == 16000 and len(d2) == 160
              and np.allclose(d2, audio[-160:], atol=1 / 32768), len(d2))

print()
if fails:
    print(f"FAILED: {len(fails)} 项 -> {fails}")
    sys.exit(1)
print("ALL PASS" if wav_checked else "已执行项通过，SKIP write_unit_wavs")
