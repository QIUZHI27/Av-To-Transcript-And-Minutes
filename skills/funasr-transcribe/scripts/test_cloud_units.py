# -*- coding: utf-8 -*-
"""cloud 引擎离线单测：百炼三通道的纯逻辑与解析（全程 mock，零网络零 API 花费）。

运行：python scripts/test_cloud_units.py
覆盖：云端模型选择、Filetrans 即时词表与任务轮询、Understanding 分段和跨段声纹、
      Omni 请求与逐段后处理、cloud_post 退避重试、密钥获取及音频边界。
"""
import os
import sys
import tempfile
import types
import shutil
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qwen_asr
from qwen_asr import (_cloud_hotword_vocab, _cloud_omni_seg, cloud_transcribe_batch,
                      load_dashscope_key, drop_trailing_pseudo_stop)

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

print("[3] 云端模型选择与参数冲突")


def test_cloud_cli():
    """用不存在的素材在参数解析后终止，不加载真实模型或凭据。"""
    import io
    from contextlib import redirect_stderr
    from unittest.mock import Mock, patch

    with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, torch=Mock()):
        argv = [str(Path(td) / "missing.wav"), "--engine", "cloud", "--device", "cuda:0", "--vad", "fsmn"]
        cfg = Path(td) / "job.json"
        cfg.write_text('{"cloud_model":"message"}', encoding="utf-8")
        for name, extra, expected, error in [
            ("本地文件默认使用 Filetrans", [], "filetrans", None),
            ("显式 auto 使用 Filetrans", ["--cloud-model", "auto"], "filetrans", None),
            ("可显式选择 Understanding", ["--cloud-model", "understanding"], "understanding", None),
            ("可显式选择 Omni", ["--cloud-model", "omni"], "omni", None),
            ("拒绝旧参数 message", ["--cloud-model", "message"], None, "message"),
            ("拒绝已停用的分块参数", ["--cloud-chunked"], None, "--cloud-chunked"),
            ("拒绝旧任务配置", ["--job-config", str(cfg)], None, "云端模型无效"),
            ("拒绝 Understanding 与 URL 混用", ["--cloud-model", "understanding",
                                             "--cloud-url", "https://example.org/a.wav"], None, "--cloud-url"),
        ]:
            log = io.StringIO()
            with redirect_stderr(log):
                try:
                    qwen_asr.run_single(argv + extra)
                except SystemExit as exc:
                    if error:
                        check(name, exc.code == 2 and error in log.getvalue(), str(exc))
                    else:
                        check(name, "音频文件不存在" in str(exc)
                              and qwen_asr.CLOUD_MODELS[expected] in log.getvalue(), log.getvalue())
                else:
                    check(name + " 应在处理音频前退出", False)


test_cloud_cli()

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

        args.rttm = True
        run()
        rows = path.with_suffix(".rttm").read_text(encoding="utf-8").splitlines()
        check("Filetrans 引擎直出 RTTM", len(rows) == 2 and " 甲 " in rows[0] and " spk1 " in rows[1])
        args.rttm = False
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
        plain = json.loads(path.read_text(encoding="utf-8"))
        check("filetrans 空参数仍传对象，不分人模式不保留说话人标签",
              fake.post.call_args.kwargs["json"]["parameters"] == {} and plain["text"] == "示例专名"
              and all(line["spk"] is None and not line["spk_name"] for line in plain["lines"]))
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


def test_filetrans_oss():
    """临时对象只在任务期间存在。模拟成功、失败、超时、冲突与清理异常。"""
    from unittest.mock import Mock, patch
    import json
    import re

    secret = "mock-private"
    signed_url = f"https://example.org/a.wav?signature={secret}"
    env = dict(OSS_ENDPOINT="oss.example.org", OSS_BUCKET="example",
               OSS_ACCESS_KEY_ID="test-id", OSS_ACCESS_KEY_SECRET=secret)
    sdk, logs = Mock(), []
    bucket = sdk.Bucket.return_value
    bucket.sign_url.return_value = signed_url
    bucket.object_exists.return_value = False
    args = types.SimpleNamespace(cloud_url=None, diarize=True, language=None, srt=False)
    with patch.dict(os.environ, env), patch.dict(sys.modules, oss2=sdk), \
            patch.object(qwen_asr, "load_dashscope_key", return_value=secret), \
            patch.object(qwen_asr, "_filetrans_request") as request, tempfile.TemporaryDirectory() as td:
        audio = Path(td) / "private-recording.wav"
        audio.write_bytes(b"fixture")
        path = audio.with_suffix(".json")

        def run():
            qwen_asr.run_cloud_filetrans(args, path, None, None, None, None, {},
                                         logs.append, qwen_asr.time.time(), audio, local_wav=audio)

        request.return_value = ({"sentences": [{"text": "测试", "end_time": 300}]}, {})
        run()
        key, wav = bucket.put_object_from_file.call_args.args
        headers = bucket.put_object_from_file.call_args.kwargs["headers"]
        check("私有上传、随机对象名、禁止覆盖", re.fullmatch(r"av-transcribe/[a-f0-9]{32}\.wav", key)
              and wav == str(audio) and headers["x-oss-object-acl"] == "private"
              and headers["x-oss-forbid-overwrite"] == "true" and sdk.Bucket.call_args.args[1].startswith("https://"))
        check("仅提交一次，签名及删除对象一致", request.call_count == 1
              and request.call_args.args[1] == signed_url and bucket.sign_url.call_args.args[:2] == ("GET", key)
              and bucket.delete_object.call_args.args == (key,) and bucket.object_exists.call_args.args == (key,))
        data = json.loads(path.read_text(encoding="utf-8"))
        check("产物与日志无签名", "url" not in data and data["engine"] == qwen_asr.CLOUD_MODELS["filetrans"]
              and secret not in str(data) + "".join(logs))
        path.unlink()
        bucket.reset_mock()
        request.side_effect = SystemExit("查询失败")
        try:
            run()
        except SystemExit as exc:
            check("识别异常仍删除临时对象", str(exc) == "查询失败" and bucket.delete_object.call_count == 1
                  and not path.exists())
        else:
            check("识别失败不得静默成功", False)
        request.reset_mock(side_effect=True)
        for stage in ("签名", "超时", "冲突"):
            bucket.reset_mock(side_effect=True)
            if stage == "签名":
                bucket.sign_url.side_effect = RuntimeError(signed_url)
            else:
                bucket.put_object_from_file.side_effect = TimeoutError(signed_url)
                bucket.object_exists.side_effect = [True, False]
                bucket.head_object.return_value.headers = {}
                if stage == "超时":
                    def recover_metadata(key):
                        return types.SimpleNamespace(headers=bucket.put_object_from_file.call_args.kwargs["headers"])
                    bucket.head_object.side_effect = recover_metadata
            try:
                run()
            except SystemExit as exc:
                check(f"OSS {stage}失败脱敏，按归属清理", not request.called and not path.exists()
                      and bucket.delete_object.call_count == int(stage != "冲突")
                      and secret not in str(exc) + "".join(logs))
            else:
                check(f"OSS {stage}失败不得继续提交", False)
        bucket.reset_mock(side_effect=True)
        bucket.delete_object.side_effect = RuntimeError(secret)
        run()
        check("清理失败告警且不丢失已付费结果", path.exists() and any("清理未确认" in line for line in logs)
              and secret not in "".join(logs))
        sdk.reset_mock()
        with patch.dict(os.environ, OSS_BUCKET=""):
            with qwen_asr.filetrans_source(signed_url, audio, logs.append) as source:
                check("已有 URL 跳过 OSS", source == signed_url and not sdk.Bucket.called)
            for url in (None, "", "file:///a.wav"):
                try:
                    with qwen_asr.filetrans_source(url, audio, logs.append):
                        check("参数无效不得上传", False)
                except SystemExit as exc:
                    check("无配置或无效 URL 提前退出", not sdk.Bucket.called and
                          ("understanding" if url is None else "HTTP") in str(exc))
    check("OSS 测试临时目录已回收", not Path(td).exists())


test_filetrans_oss()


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
    subs = qwen_asr.cloud_sentence_subtitles([first, second], args)
    main = [s for s in subs if s["spk"] == 0]
    check("长句按比例切分，短插话不截短原发言", len(main) >= 2
          and "".join(s["text"] for s in main) == first["text"] and main[-1]["end_ms"] == 2000
          and main[0]["end_ms"] > 300 and subs[1]["text"] == "嗯。"
          and all(s["start_ms"] < s["end_ms"] and len(s["text"]) <= 8 for s in subs))


test_understanding_speakers_and_subtitles()

print("[5] cloud_transcribe_batch 保序与后处理（mock 段级函数）")

saved_om = qwen_asr._cloud_omni_seg


class _Matcher:
    def apply_text(self, t):
        return (t.replace("x", "X"),)


try:
    qwen_asr._cloud_omni_seg = lambda p, ctx: f"全{p}"
    ctx = {"model": "omni", "key": "k", "log": lambda m: None}
    out = cloud_transcribe_batch(["c", "a", "b"], ctx)
    check("Omni 保留输入次序", [o["transcription"] for o in out] == ["全c", "全a", "全b"], out)
    check("Omni 无字级时间戳", all("cloud_words" not in o for o in out), out)

    out = cloud_transcribe_batch(["x"], ctx, t2s=lambda s: s + "T",
                                 itn=lambda s: s + "I", matcher=_Matcher())
    check("后处理链 t2s→itn→replace", out[0]["transcription"] == "全XTI", out[0]["transcription"])
finally:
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

print("[7] 段边界伪标点防护（逐段上传专用）")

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

print("[8] write_unit_wavs 边界钳制（越界段会让云端整批失败）")

# 业务规则：切给云端的每个 wav 都必须 ≥10ms 有效音频。pyannote 会给出越过音频末尾的
# 回合（实测 614.9s 素材出现 614.956–614.973s 的段），越界切片写出 0 帧 wav，
# Omni 报 The audio is empty，一个坏段拖垮整份稿子。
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
