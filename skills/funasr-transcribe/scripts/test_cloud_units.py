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

def test_cloud_filetrans():
    """只模拟 HTTP 边界，核对实际请求、存盘内容与失败时的脱敏。"""
    import json
    from unittest.mock import Mock, patch

    args = types.SimpleNamespace(cloud_url="https://example.org/a.wav?sig=mock-secret",
                                 hotwords="示例,专名", diarize=True, language="zh", srt=False)
    url = "https://example.org/result.json?sig=mock-secret"
    submitted = _Resp(200, {"output": {"task_id": "fixture"}})
    done = {"task_status": "SUCCEEDED", "results": [
        {"subtask_status": "SUCCEEDED", "transcription_url": url}]}
    usage = {"input_tokens": 34, "output_tokens": 10, "duration": 2}
    result = _Resp(200, {"transcripts": [{"sentences": [
        {"text": "示例", "speaker_id": 0, "begin_time": 50, "end_time": 700},
        {"text": "专名", "speaker_id": "1", "begin_time": 750, "end_time": 1900}]}]})
    logs = []
    fake = _ReqModule([])
    fake.post = Mock(return_value=submitted)
    fake.get = Mock(side_effect=[_Resp(200, {"output": {"task_status": "RUNNING"}}),
                                 _Resp(200, {"output": done, "usage": dict(usage, url=url)}), result])
    with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, requests=fake), \
            patch.object(qwen_asr, "load_dashscope_key", return_value="mock-secret"), \
            patch.object(qwen_asr.time, "sleep", return_value=None):
        path = Path(td) / "test.json"

        def run():
            qwen_asr.run_cloud_filetrans(args, path, None, None, None, None, {0: "甲"},
                                         logs.append, qwen_asr.time.time(), path.with_suffix(".wav"))

        run()
        request = fake.post.call_args.kwargs["json"]
        check("filetrans 单个文件列表与识别参数", request["input"] == {"file_urls": [args.cloud_url]}
              and request["parameters"] == {"vocabulary": {"示例": 4, "专名": 4},
                                             "language_hints": ["zh"], "diarization_enabled": True})
        check("filetrans 只提交一次，下载不发送凭据", fake.post.call_count == 1
              and fake.get.call_count == 3 and fake.get.call_args.args == (url,)
              and "headers" not in fake.get.call_args.kwargs)
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        check("filetrans 逐句标签、显示名、毫秒时间", data["text"] == "示例专名"
              and [(s["spk"], s["spk_name"], s["start_ms"], s["end_ms"], s["sentence"])
                   for s in data["lines"]] == [(0, "甲", 50, 700, True), (1, None, 750, 1900, True)])
        check("filetrans 仅保存数值用量，无签名", data["usage"] == usage and "mock-secret" not in raw)
        path.unlink()
        args.hotwords, args.diarize, args.language = None, False, None
        fake.get.side_effect = [_Resp(200, {"output": {"task_status": "SUCCEEDED",
                                                       "transcription_url": url}}), result]
        run()
        check("filetrans 空参数仍传对象，兼容直接下载链接",
              fake.post.call_args.kwargs["json"]["parameters"] == {}
              and json.loads(path.read_text(encoding="utf-8"))["text"] == "示例专名")
        path.unlink()
        for name, responses in [
            ("查询失败", [_Resp(403, text=url)]),
            ("异常状态", [_Resp(200, {"output": {"task_status": "UNKNOWN", "message": url}})]),
            ("子任务失败", [_Resp(200, {"output": dict(done, results=[{"subtask_status": "FAILED",
                                                                       "transcription_url": url}])})]),
            ("下载异常", [_Resp(200, {"output": done}), NetErr(url)]),
            ("缺失转写内容", [_Resp(200, {"output": done}), _Resp(200, {"message": url})]),
        ]:
            fake.get.side_effect = responses
            try:
                run()
            except SystemExit as exc:
                check("filetrans " + name + "退出且脱敏", not path.exists() and
                      "mock-secret" not in str(exc) + "".join(logs))
            else:
                check("filetrans " + name + "必须退出", False)
    check("filetrans 测试临时目录已回收", not Path(td).exists())


test_cloud_filetrans()


def test_understanding():
    """使用样本索引代替音频，模拟分段、编码和 HTTP，不加载推理设备。"""
    from unittest.mock import Mock, patch

    def response(text, reason="stop"):
        choice = {"finish_reason": reason, "message": {"content": [{"text": text}]}}
        return {"output": {"choices": [choice]}, "usage": {"input_tokens": 7, "output_tokens": 4}}

    parse = qwen_asr.parse_understanding
    parsed = parse(response("[SPK 2|1.25–2.3]好\n[SPK0|0.5-1.5]开会"), 48000, 80000)
    check("Understanding 毫秒偏移、重叠排序、轻微越界钳制", parsed == [
        dict(start_ms=3500, end_ms=4500, spk=0, text="开会", sentence=True),
        dict(start_ms=4250, end_ms=5000, spk=2, text="好", sentence=True)])
    check("Understanding 明确静音", parse(response("[静音]"), 0, 16000) == [])
    for name, payload in [
        ("空结果", response("")), ("缺字段", {}), ("截断", response("[SPK1|0-1]好", "length")),
        ("混入无时间段的文本", response("[SPK0|0-1]好\n未标记")),
        ("两条粘连", response("[SPK0|0-1]好[SPK1|0-1]是")),
        ("结束越界", response("[SPK1|0-2.1]好")), ("起点越界", response("[SPK1|1-1.5]好")),
        ("起止颠倒", response("[SPK1|0.9-0.1]好")),
    ]:
        try:
            parse(payload, 0, 16000)
        except qwen_asr.UnderstandingOutputError:
            check("Understanding 拒绝" + name, True)
        else:
            check("Understanding 拒绝" + name, False)

    args = types.SimpleNamespace(device="cuda:0", hotwords="样词", language="zh")
    # 让真正的请求构造、响应解析和错误分类贯穿同一条测试路径。
    sf = types.SimpleNamespace(write=Mock(side_effect=lambda buf, *a, **kw: buf.write(b"RIFF")))
    fake = _ReqModule([])
    special = _Resp(400, text="Something went wrong with the output")
    ok = _Resp(200, response("[SPK0|0-2]示例"))
    with patch.dict(sys.modules, requests=fake, soundfile=sf), \
            patch.object(qwen_asr, "load_dashscope_key", return_value="fixture"), \
            patch.object(qwen_asr, "understanding_windows") as windows:
        usage = {}
        audio = range(96000)
        windows.return_value = [(0, 32000), (32000, 96000)]
        fake.post = Mock(side_effect=[ok, special, ok, ok])
        blocks = list(qwen_asr.understanding_blocks(audio, args, lambda _: None, usage))
        call = fake.post.call_args_list[0]
        body = call.kwargs["json"]
        msg, = body["input"]["messages"]
        prompt, media = msg["content"]
        check("Understanding 原生模型、接口与参数", body["model"] == "qwen-audio-3.1-understanding"
              and call.args[0].endswith("/api/v1/services/aigc/multimodal-generation/generation")
              and call.kwargs["headers"]["Authorization"] == "Bearer fixture"
              and body["parameters"] == {"sample_rate": 16000, "incremental_output": False})
        check("Understanding 语言、热词与单段 WAV", msg["role"] == "user" and prompt["type"] == "text"
              and "样词" in prompt["text"] and "zh" in prompt["text"]
              and media == {"type": "input_audio", "input_audio": {
                  "format": "wav", "data": "data:audio/wav;base64,UklGRg=="}})
        slices = [(c.args[1].start, c.args[1].stop) for c in sf.write.call_args_list]
        check("Understanding 指定 400 仅拆失败段，无重发或漏段",
              slices == [(0, 32000), (32000, 96000), (32000, 64000), (64000, 96000)]
              and [rows[0]["start_ms"] for rows in blocks] == [0, 2000, 4000]
              and usage == {"input_tokens": 21, "output_tokens": 12})

        # 连续拆 8 次后先成功两个最小片，下一次在可继续拆的片段上失败，验证次数而非时长限制。
        silent = _Resp(200, response("[静音]"))
        for name, seconds, replies in [
            ("普通参数错误", 10, [_Resp(400, text="invalid audio")]),
            ("鉴权失败", 10, [_Resp(401)]), ("网络失败", 10, [NetErr("offline")]),
            ("最短片段", 1, [special]),
            ("八次拆分上限", 320, [special] * 8 + [silent, silent, special]),
        ]:
            windows.return_value = [(0, seconds * 16000)]
            fake.post = Mock(side_effect=replies)
            try:
                list(qwen_asr.understanding_blocks(range(seconds * 16000), args, lambda _: None, {}))
            except SystemExit:
                check("Understanding " + name + "终止，不多发请求", fake.post.call_count == len(replies))
            else:
                check("Understanding " + name + "必须退出", False)


test_understanding()


def test_understanding_speakers_and_subtitles():
    from unittest.mock import patch, Mock
    import numpy as np

    model = Mock()
    model.model.parameters.return_value = iter([types.SimpleNamespace(device="test")])
    fake = types.SimpleNamespace(AutoModel=lambda **kw: model)
    def row(start, spk):
        return dict(start_ms=start, end_ms=start + 2000, spk=spk, text="第一句，第二句。第三句。")

    blocks = [[row(0, 0), row(2000, 1)], [row(4000, 0), row(6000, 1), row(8000, 2)]]
    # 第二段局部编号对调，且多一位说话人。新编号只给未匹配者。
    vectors = [(np.eye(3)[:2], [0, 1]), (np.eye(3)[[1, 0, 2]], [0, 1, 2])]
    with patch.dict(sys.modules, {"funasr": fake}), patch.object(
            qwen_asr, "extract_segment_embeddings", side_effect=vectors):
        qwen_asr.join_understanding_speakers(blocks, None, "test", lambda _: None)
    check("跨段按声纹拼合，不能沿用分段内编号", [r["spk"] for r in blocks[1]] == [1, 0, 2])
    args = types.SimpleNamespace(max_line=8, min_dur=0, max_cps=0)
    first = row(0, 0)
    second = dict(row(300, 1), text="嗯。", end_ms=750)
    subs = qwen_asr.understanding_subtitles([first, second], args)
    main = [s for s in subs if s["spk"] == 0]
    check("长句按比例切分，短插话不截短原发言", len(main) >= 2
          and "".join(s["text"] for s in main) == first["text"] and main[-1]["end_ms"] == 2000
          and main[0]["end_ms"] > 300 and subs[1]["text"] == "嗯。"
          and all(s["start_ms"] < s["end_ms"] and len(s["text"]) <= 8 for s in subs))


test_understanding_speakers_and_subtitles()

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
