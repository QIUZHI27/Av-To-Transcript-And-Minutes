#!/usr/bin/env python3
"""test_tools_units.py — tools/ 下三个工具的自检（零依赖，不需要模型与网络）。

覆盖的是纯逻辑：manifest 产物枚举、MCP 参数校验与 job 幂等键、索引的分词与解析、
泳道图的渲染与时间轴换算。这些地方出错不会崩，只会给出错的结果，
比崩溃更难发现，所以单独压一遍。

跑法：python tests/test_tools_units.py
"""
import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

passed = failed = skipped = 0


def skip(reason):
    global skipped
    skipped += 1
    print(f"  SKIP {reason}")


def check(name, cond, detail=""):
    global passed, failed
    if cond is True:
        passed += 1
        print(f"  PASS {name}")
    else:
        failed += 1
        print(f"  FAIL {name} {detail}")


def check_equal(name, actual, expected):
    check(name, actual == expected, f"{actual!r} != {expected!r}")


def test_manifest_item():
    print("[1] 运行清单：产物枚举与状态记录")
    import av_to_transcript_and_minutes as pipe
    with tempfile.TemporaryDirectory(prefix="manifest_srt_") as td:
        out = Path(td)
        media = out / "会议.wav"
        media.write_bytes(b"x" * 100)
        stem_dir = out / "会议"
        stem_dir.mkdir()
        (stem_dir / "会议原文-会议.md").write_text("x", encoding="utf-8")
        (stem_dir / "会议原文-会议.docx").write_bytes(b"PK")
        item = pipe.manifest_item(media, out, "done", None, 12.5)
        check("状态记录", item["status"] == "done")
        check("耗时记录", item["seconds"] == 12.5)
        expected = {stem_dir / f"会议原文-会议{ext}" for ext in (".md", ".docx")}
        check("产物路径完整且不重复", len(item["artifacts"]) == 2
              and set(map(Path, item["artifacts"])) == expected, item["artifacts"])
        failure = pipe.manifest_item(media, out, "failed", "boom", 1.0)
        check("失败带错误原因", failure["status"] == "failed" and failure.get("error") == "boom")
        subtitle = stem_dir / "会议原文-会议.srt"
        subtitle.write_text("1", encoding="utf-8")
        added = pipe.manifest_item(media, out, "done", None, 1.0)["artifacts"]
        check("字幕存在时列入清单", len(added) == 3 and set(map(Path, added)) == expected | {subtitle}, added)
        subtitle.unlink()
        remaining = pipe.manifest_item(media, out, "done", None, 1.0)["artifacts"]
        check("字幕删除后保留其余产物", len(remaining) == 2 and set(map(Path, remaining)) == expected, remaining)


def test_output_naming():
    print("[N] 成稿命名：主题口径与历史口径")
    import av_to_transcript_and_minutes as pipe
    from minutes_sidecar import find_minutes
    media = Path("录音机-20261207-0911.m4a")
    # 业务规则：给了主题就出「原文-<主题>-<日期>」，日期取录音名里的 8 位录制日
    check("主题原文名", pipe.output_stem(media, True, "白胚检测") == "原文-白胚检测-20261207",
          pipe.output_stem(media, True, "白胚检测"))
    check("主题名不含「会议」", "会议" not in pipe.output_stem(media, True, "白胚检测"))
    # 主题自带横线时不能被截断：日期只掐最后一段
    check("主题含横线完整保留",
          pipe.output_stem(media, True, "白胚-检测-闭环") == "原文-白胚-检测-闭环-20261207",
          pipe.output_stem(media, True, "白胚-检测-闭环"))
    # 未给主题：保持历史命名，既有调用方与缓存目录结构不被打断
    check("无主题回落历史名",
          pipe.output_stem(media, True) == "会议原文-录音机-20261207-0911")
    check("无主题转写名", pipe.output_stem(media, False) == "转写文稿-录音机-20261207-0911")
    # 主题为空/全空白等同于未给，避免产出「原文--20261207」这种残缺名
    check("空主题回落", pipe.output_stem(media, True, "  ") == "会议原文-录音机-20261207-0911")
    # 路径分隔符必须清掉：它直接拼进文件名，一个斜杠就会把产物写到别的目录
    check("非法字符清洗", pipe.output_stem(media, True, "a/b:c*d") == "原文-a_b_c_d-20261207")

    # 纪要发现：主题口径与历史口径都要认，且不能靠「去掉首个 - 前缀」反推
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "纪要-白胚检测-20261207.docx").write_bytes(b"PK")
        got = find_minutes(d, None, "原文-白胚检测-20261207")
        check("主题口径找到纪要", got is not None and got.name == "纪要-白胚检测-20261207.docx", got)
        # 主题自带横线仍要命中
        (d / "纪要-白胚-检测-20261207.docx").write_bytes(b"PK")
        got2 = find_minutes(d, None, "原文-白胚-检测-20261207")
        check("含横线主题找到纪要",
              got2 is not None and got2.name == "纪要-白胚-检测-20261207.docx", got2)


def test_mcp_params():
    print("[2] MCP：参数白名单与命令拼装")
    import mcp_server as m
    cmd = m.build_cmd("a.wav", {"meeting": True, "srt": True, "asr_engine": "qwen"})
    check("布尔开关成对出现", "--meeting" in cmd and "--srt" in cmd)
    check("带值参数成对出现", cmd[cmd.index("--asr-engine") + 1] == "qwen")
    check("位置参数是第一个", cmd[2] == "a.wav")
    try:
        m.build_cmd("a.wav", {"拼错的键": True})
        check("未知参数被拒", False)
    except ValueError as exc:
        check("未知参数被拒", "不认识的参数：拼错的键" in str(exc), exc)
    # None/False 不能变成 "--output None"
    cmd2 = m.build_cmd("a.wav", {"output": None, "meeting": False})
    check("假值不落命令行", "--output" not in cmd2 and "--meeting" not in cmd2)


def test_job_key_idempotent():
    print("[3] MCP：job 幂等键")
    import mcp_server as m
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "a.wav"
        f.write_bytes(b"abc" * 1000)
        k1 = m.job_key(f, {"meeting": True})
        k2 = m.job_key(f, {"meeting": True})
        k3 = m.job_key(f, {"srt": True})
        check("同内容同参数同键", k1 == k2)
        check("参数不同键不同", k1 != k3)
        # 旧版任务最后一位为 None。改云端默认模型只应使旧 cloud 结果失效。
        with patch.object(m, "ROOT", Path(td)), patch.dict(os.environ, ASR_ENGINE="cloud"):
            for opts, engine in (({}, "cloud"), ({"asr_engine": "cloud"}, "cloud"),
                                 ({"asr_engine": "qwen"}, "qwen")):
                old = m.state.digest([os.path.normcase(str(f.resolve())), m.content_hash(f),
                                      opts, [None, None], engine, None])[:16]
                check_equal(f"MCP 切换默认模型只更新云端任务 {opts}", m.job_key(f, opts) != old,
                            engine == "cloud")
            keys = {name: m.job_key(f, {"cloud_model": name})
                    for name in ("auto", "filetrans", "understanding", "omni")}
            check("MCP 云端默认与显式 Filetrans 同键", m.job_key(f, {}) == keys["auto"] == keys["filetrans"])
            check_equal("MCP 三种云端模型各自独立", len(set(keys.values())), 3)
            previous = m.state.digest([os.path.normcase(str(f.resolve())), m.content_hash(f), {},
                                       [None, None], "cloud", "qwen-audio-3.1-understanding"])[:16]
            check("MCP 不会复用原先的默认 Understanding 任务", previous != m.job_key(f, {}))
        # 内容变化必须换键，否则会把旧结果当新素材
        f.write_bytes(b"abd" * 1000)
        check("内容变化换键", m.job_key(f, {"meeting": True}) != k1)


def test_cloud_model_routing():
    import av_to_transcript_and_minutes as pipe
    import contextlib
    import io
    import subprocess
    print("[3a] 云端模型选择与旧缓存隔离")
    url = "https://example.invalid/sample.wav"
    for args, expected in [
        ([], "filetrans"),
        (["--cloud-model=auto"], "filetrans"),
        (["--cloud-url", url], "filetrans"),
        (["--cloud-url=" + url, "--cloud-model", "auto"], "filetrans"),
        (["--cloud-model", "understanding"], "understanding"),
        (["--cloud-model=omni"], "omni"),
    ]:
        extra, model = pipe.resolve_asr_extra("cloud", args)
        check_equal(f"解析模型 {args}", (model, extra[-2:]), (expected, ["--cloud-model", expected]))
    check_equal("本地引擎不追加云端参数", pipe.resolve_asr_extra("aed", []), ([], None))
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        wav = root / "sample.wav"
        wav.write_bytes(b"fixture")
        # 覆盖旧版的“分人整文件”和“不分人”两种默认缓存名。
        for name in ("转写结果_cloud_整文件v2.json", "转写结果_不分人_cloud.json",
                     pipe.asr_cache_name(engine="cloud", extra=["--cloud-model", "message"])):
            legacy = root / name
            pipe._write_json(legacy, {"text": "旧模型"})
        url_args = ["--cloud-url", url, "--cloud-model", "filetrans"]
        pipe._write_json(root / pipe.asr_cache_name(engine="cloud", extra=url_args),
                         {"segments": [{"text": "旧结果没有分人信息"}]})
        sent = {"start_ms": 10, "end_ms": 700, "text": "你好。", "spk": 0}

        def recognize(cmd, **kwargs):
            cfg = json.loads(Path(cmd[cmd.index("--job-config") + 1]).read_text(encoding="utf-8"))
            model = cmd[cmd.index("--cloud-model") + 1]
            pipe._write_json(wav.with_suffix(".json"), {"text": model, "hotwords": cfg.get("hotwords"),
                                                        "lines": [sent], "sentences": [sent]})

        def transcribe(**kwargs):
            return pipe.call_asr(wav, {"engine": "cloud", "verbose": True, **kwargs})

        with patch.object(pipe, "run_child", side_effect=recognize) as child, \
                patch.object(pipe, "asr_worker", side_effect=AssertionError("Filetrans 不走常驻进程")):
            for single in (False, True):
                check_equal(f"新默认不复用历史结果 single={single}",
                            transcribe(no_diarize=single, verbose=False)["text"], "filetrans")
            transcribe(extra=["--cloud-model", "filetrans", "--max-line", "28"],
                       names="0=甲", vtt=True)
            transcribe(extra=["--cloud-model=auto"])
            check_equal("显式同模型改名补字幕不重转", child.call_count, 2)
            check("新模型缓存字幕采用本次姓名", "[甲] 你好。" in wav.with_suffix(".vtt").read_text("utf8"))
            for model in ("understanding", "omni"):
                check_equal(f"显式选择 {model}", transcribe(extra=["--cloud-model=" + model])["text"], model)
                check_equal("显式子模型能复用本模型缓存", transcribe(extra=["--cloud-model", model])["text"], model)
            check_equal("热词传入新模型并隔离缓存", transcribe(hotwords="示例")["hotwords"], "示例")
            check_equal("仅模型和热词变化触发新识别", child.call_count, 5)
            for flags in (["--cloud-model=message"], ["--cloud-chunked"], ["--cloud-url-env"],
                          ["--cloud-model", "understanding", "--cloud-url", url],
                          ["--cloud-model=message", "--cloud-model=filetrans"]):
                try:
                    transcribe(extra=flags)
                    check("旧参数或冲突不得复用缓存", False, flags)
                except pipe.argparse.ArgumentError:
                    check("旧参数或冲突在读取缓存前拒绝", child.call_count == 5)
            check_equal("不复用旧版 Filetrans 缓存", transcribe(extra=url_args)["text"], "filetrans")
            signed = url + "?Signature=fixture-secret"

            def warn(cmd, **kwargs):
                recognize(cmd, **kwargs)
                return subprocess.CompletedProcess(cmd, 0, stderr="[warn] OSS 清理失败 " + signed)

            child.side_effect = warn
            with contextlib.redirect_stderr(io.StringIO()) as err:
                transcribe(extra=["--cloud-url=" + signed], verbose=False)
            command = child.call_args.args[0]
            check("签名链接仅交给本次子进程，清理告警可见", "--cloud-url-env" in command
                  and child.call_args.kwargs["env"].get("AV2M_CLOUD_URL") == signed
                  and "清理失败" in err.getvalue() and "fixture-secret" not in str(command) + err.getvalue()
                  and not any(b"fixture-secret" in f.read_bytes() for f in root.iterdir()))
            before = child.call_count
            child.side_effect = subprocess.CalledProcessError(1, command)
            try:
                transcribe(verbose=False, hotwords="失败模拟")
                check("Filetrans 失败不自动切换", False)
            except subprocess.CalledProcessError:
                check("Filetrans 失败只提交一次，清理临时配置", child.call_count == before + 1
                      and not (root / "_asr_job.json").exists())


def test_index_parse():
    print("[4] 索引：转写稿与纪要的解析")
    import meeting_index as mi
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        md = d / "会议原文-x.md"
        md.write_text("# 会议原文\n\n[00:00] 张三：今天讨论预算。\n[00:05] 李四：好的。\n",
                      encoding="utf-8")
        segs, kind = mi.load_source(md)
        check("识别为转写稿", kind == "transcript")
        check("切出两段发言", len(segs) == 2, len(segs))
        check("说话人解析正确", segs[0]["speaker"] == "张三")
        check("时间戳解析正确", segs[0]["ts"] == "00:00")

        minutes = d / "会议纪要-x.md"
        minutes.write_text("# 会议纪要\n\n## 会议结论\n本次通过了预算。\n\n## 关键决策\n决定采用方案A。\n",
                           encoding="utf-8")
        segs2, kind2 = mi.load_source(minutes)
        check("识别为纪要", kind2 == "minutes")
        check("按小节切块", len(segs2) == 2, len(segs2))

        js = d / "转写结果.json"
        js.write_text(json.dumps({"lines": [
            {"spk": 0, "spk_name": "张三", "start_ms": 65000, "end_ms": 70000, "text": "预算"}]},
            ensure_ascii=False), encoding="utf-8")
        segs3, kind3 = mi.load_source(js)
        check("json 解析成发言", len(segs3) == 1 and segs3[0]["speaker"] == "张三")
        check("毫秒换算成时间戳", segs3[0]["ts"] == "01:05", segs3[0]["ts"])


def test_index_search_cn():
    print("[5] 索引：中文子串检索（trigram）")
    import meeting_index as mi
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "i.db"
        src = Path(td) / "会议原文-y.md"
        src.write_text("# x\n\n[00:00] 张三：这批胚布的白配检测有问题。\n", encoding="utf-8")
        mi.main(["add", str(src), "--db", str(db)])
        # 三字以上走 trigram
        rc = mi.main(["search", "白配检测", "--db", str(db)])
        check("三字子串命中", rc == 0)
        # 两字走 LIKE 兜底
        rc2 = mi.main(["search", "胚布", "--db", str(db)])
        check("两字词命中", rc2 == 0)
        rc3 = mi.main(["search", "完全不存在", "--db", str(db)])
        check("无命中返回 1", rc3 == 1)
        # 幂等：同一文件重复 add 应跳过
        mi.main(["add", str(src), "--db", str(db)])
        # 显式 close：Windows 上未关闭的连接会让临时目录删不掉（WinError 32）
        conn = sqlite3.connect(str(db))
        n = conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
        conn.close()
        check("重复索引不重复入库", n == 1, n)


def test_timeline_render():
    print("[6] 泳道图：时间轴换算与渲染")
    import re
    import speaker_timeline as st
    segs = [
        {"spk": "张三", "start": 0, "end": 30000, "text": "开场"},
        {"spk": "李四", "start": 30000, "end": 60000, "text": "回应"},
        {"spk": "张三", "start": 60000, "end": 90000, "text": "总结"},
    ]
    html = st.render(segs, 90000, [{"start_ms": 30000, "end_ms": 32000}], "<测试会议>")
    check("含两条泳道标签", html.count('class="lane-label"') == 2)
    check("含三条发言块", html.count('class="seg"') == 3)
    check("含重叠标记", 'class="ov"' in html)
    check("标题被转义", "&lt;测试会议&gt;" in html and "<测试会议>" not in html)
    spans = sorted((float(left), float(width)) for left, width in re.findall(
        r'class="seg" style="left:([\d.]+)%;width:([\d.]+)%;', html))
    check("三块起点和宽度均按总时长换算", len(spans) == 3 and all(
        abs(left - i * 100 / 3) < .001 and abs(width - 100 / 3) < .001
        for i, (left, width) in enumerate(spans)), spans)
    # XSS：文本里的尖括号不能原样进 HTML
    evil = [{"spk": "<b>x</b>", "start": 0, "end": 1000, "text": "<script>alert(1)</script>"}]
    h2 = st.render(evil, 1000, [], "t")
    check("说话人名被转义且保留", "&lt;b&gt;x&lt;/b&gt;" in h2 and "<b>x</b>" not in h2)
    check("正文被转义且保留", "&lt;script&gt;alert(1)&lt;/script&gt;" in h2.replace("&amp;", "&")
          and "<script>" not in h2)


def test_fmt_ts():
    print("[7] 时间格式")
    import speaker_timeline as st
    check("分钟级", st.fmt_ts(65000) == "01:05", st.fmt_ts(65000))
    check("小时级", st.fmt_ts(3725000) == "1:02:05", st.fmt_ts(3725000))
    check("负数兜底", st.fmt_ts(-5) == "00:00", st.fmt_ts(-5))


def test_minutes_quality():
    print("[8] 纪要导出与校验")
    import minutes_quality as mq
    with tempfile.TemporaryDirectory() as root, patch.object(Path, "home", return_value=Path(root)), \
            patch.dict(os.environ, {"MEETING_SKILL_DIR": ""}):
        check("未安装时不使用仓库副本", mq._skill_dir() is None)
        agents = Path(root) / ".agents/skills/meeting-notes-expert"
        legacy = Path(root) / ".codex" / "skills" / agents.name
        claude = Path(root) / ".claude/skills/meeting-notes-expert"
        custom = Path(root) / "custom"
        for path, expected in ((legacy, None), (claude, claude), (agents, agents), (custom, agents)):
            (path / "scripts").mkdir(parents=True)
            (path / "scripts/validate_minutes.py").touch()
            check(f"增加 {path.relative_to(root)} 后定位到预期副本", mq._skill_dir() == expected)
        os.environ["MEETING_SKILL_DIR"] = str(custom)
        check("明确指定目录优先", mq._skill_dir() == custom)
    if mq._skill_dir() is None or importlib.util.find_spec("docx") is None:
        skip("纪要导出与校验需要独立纪要技能和 python-docx")
        return
    mod = mq._load_validator()
    check("校验器可加载", hasattr(mod, "validate"))

    good = """# 会议纪要：测试

## 会议基本信息

会议主题：测试会议
会议时间：2026-11-18

## 会议结论

本次会议决定采用方案 A。

## 关键决策

1. 决定采用方案 A 上线。

## 待办事项

| 序号 | 待办事项 | 责任人/责任部门 | 完成时间 | 优先级 | 状态 | 备注 |
|---|---|---|---|---|---|---|
| 1 | 整理上线清单 | 张三 | 11 月 20 日 | 高 | 未开始 | 优先级未明示；出处：00:10 张三 |

## 会议内容

### 议题一

讨论了上线安排，决定采用方案 A。
"""
    with tempfile.TemporaryDirectory() as td:
        md = Path(td) / "会议纪要-测试.md"
        md.write_text(good, encoding="utf-8")
        res = mq.export(md)
        check_equal("导出文件内容与返回值一致", json.loads(md.with_suffix(".json").read_text(encoding="utf-8")),
                    res["data"])
        data = res["data"]
        check("待办解析出 1 条", len(data["action_items"]) == 1,
              str(len(data["action_items"])))
        check("决策解析出 1 条", len(data["decisions"]) == 1, str(len(data["decisions"])))
        check("待办字段齐全",
              set(data["action_items"][0]) >= {"id", "task", "owner", "due",
                                               "priority", "note"})

        chk = mq.check(md, md)
        check("正常稿没有失败项", chk["status"] in ("complete", "degraded") and chk["rc"] == 0
              and not chk["fails"], chk["fails"])
        check("校验结果带 PASS 明细",
              any(r[0] == "PASS" for r in chk["results"]))

        # 禁用标注必须被抓到：这正是本次真实纪要踩过的坑
        bad = good.replace("2026-11-18", "待确认")
        bd = Path(td) / "坏纪要.md"
        bd.write_text(bad, encoding="utf-8")
        chk2 = mq.check(bd)
        check("禁用标注判失败", chk2["status"] == "failed", chk2["status"])
        check("失败项定位到禁用标注",
              any("禁用标注" in f["step"] for f in chk2["fails"]))

        # 数字溯源：纪要里出现源材料没有的数字应给 WARN，不是 FAIL。
        # 载体从「完成时间改成 9 月 99 日」换成往任务描述里塞一个原文没有的数字——
        # 完成时间那一列现在是具体日期且走「日期溯源」，借它触发会同时引出两条告警，
        # 断言「有没有数字溯源 WARN」就变得不可靠了。
        src = Path(td) / "原文.md"
        src.write_text("[00:10] 张三：我们做 3000 万。\n", encoding="utf-8")
        num_md = Path(td) / "数字纪要.md"
        num_md.write_text(good.replace("整理上线清单", "整理上线清单并核对 777 项"),
                          encoding="utf-8")
        chk3 = mq.check(num_md, src)
        check("编造数字给 WARN 不给 FAIL",
              any("数字溯源" in w["step"] and "777" in w["detail"] for w in chk3["warns"])
              and not chk3["fails"] and chk3["rc"] == 0, chk3["warns"])

    # 工具入口不因校验 FAIL 返回非零：纪要是人写的稿，不该让管线判死
    check_equal("纪要导出自检", mq.selftest(), 0)


def test_minutes_discovery():
    """纪要发现逻辑：新落点（录音目录）必须被发现，JSON 不得落进录音目录。

    业务规则来自 meeting-notes-expert v1.23.0 的交付口径：
      ①纪要唯一成品在录音目录 `会议纪要-<录音名>.docx`；
      ②该目录只新增这一件，结构化 JSON 属过程件，不能跟着落过去。
    这两条任一失效，用户的录音目录就会被污染或纪要永远不被校验。
    """
    print("[8b] 纪要发现与交付落点")
    import av_to_transcript_and_minutes as pipe
    if importlib.util.find_spec("docx") is None:
        skip("纪要发现需要 python-docx")
        return
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        media_dir = root / "录音"
        stem_dir = root / "separated_out" / "周会"
        media_dir.mkdir(parents=True)
        stem_dir.mkdir(parents=True)
        src = stem_dir / "会议原文-周会.md"
        src.write_text("# 会议原文：周会\n\n[00:00] 张三：开始。\n", encoding="utf-8")

        def _make_docx(p: Path) -> None:
            """写一份真实可解析的 docx；占位字节会让旁挂导出报 package 错误。"""
            import docx as _docx
            d = _docx.Document()
            d.add_heading("会议纪要：周会", 0)
            d.add_paragraph("## 会议结论")
            d.add_paragraph("本次会议决定采用方案 A。")
            d.add_paragraph("## 会议内容")
            d.add_paragraph("讨论两种方案后，决定采用方案 A。")
            d.save(str(p))

        # 规则①：纪要只存在录音目录（非 --flat 模式的常态）
        delivered = media_dir / "会议纪要-周会.docx"
        _make_docx(delivered)
        found = pipe._find_minutes(stem_dir, media_dir, "会议原文-周会")
        check("录音目录的纪要能被发现", found == delivered, str(found))

        # 工作子目录优先：同一份纪要两处都有时取工作子目录，不重复处理
        local = stem_dir / "会议纪要-周会.docx"
        _make_docx(local)
        found = pipe._find_minutes(stem_dir, media_dir, "会议原文-周会")
        check("两处都有时工作子目录优先", found == local, str(found))

        # 都没有时返回 None，调用方据此静默跳过
        local.unlink()
        delivered.unlink()
        check("无纪要时返回 None",
              pipe._find_minutes(stem_dir, media_dir, "会议原文-周会") is None)

        # 规则②：JSON 落工作子目录，录音目录不得新增文件
        import minutes_quality
        if minutes_quality._skill_dir() is not None:
            _make_docx(delivered)
            before = sorted(p.name for p in media_dir.iterdir())
            pipe.handle_minutes_sidecars(stem_dir, media_dir, "会议原文-周会", src)
            after = sorted(p.name for p in media_dir.iterdir())
            check("录音目录未被 JSON 污染", before == after, f"{before} -> {after}")
            artifact = stem_dir / "会议纪要-周会.json"
            check("JSON 落在工作子目录且有会议结论",
                  artifact.is_file() and "会议结论" in json.loads(artifact.read_text(encoding="utf-8"))["sections"])
        else:
            skip("纪要 JSON 落点需要独立纪要技能")


def test_minutes_eval():
    print("[9] 纪要质量评测")
    import minutes_eval as me
    check("中文数字展开 十五六", me._cn_to_values("十五六") >= {15, 16},
          str(sorted(me._cn_to_values("十五六"))))
    check("中文数字展开 十三四", me._cn_to_values("十三四") >= {13, 14})
    check("中文数字展开 二十", me._cn_to_values("二十") == {20})
    check("中文数字展开 三百", me._cn_to_values("三百") == {300})
    # 不能过宽：十五六不该展开出 56 这类不可能的价位
    check("中文数字不过宽", 56 not in me._cn_to_values("十五六"),
          str(sorted(me._cn_to_values("十五六"))))

    import minutes_quality
    if minutes_quality._skill_dir() is None or importlib.util.find_spec("docx") is None:
        skip("纪要评测需要独立纪要技能和 python-docx")
        return
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "原文.md"
        # 转写稿用中文数字写价格，纪要用阿拉伯数字——这是忠实整理，不能判成编造
        src.write_text("[00:05] 张三：卖个十三四块、十五六块都有。\n"
                       "[00:09] 李四：张三代号在，可成交 3000 万。\n", encoding="utf-8")
        md = Path(td) / "纪要.md"
        md.write_text(
            "# 会议纪要：价格\n\n## 会议基本信息\n\n会议主题：价格\n\n"
            "## 会议结论\n\n确认价位 13 元至 16 元。\n\n"
            "## 关键决策\n\n1. 定价区间定在 13 元至 16 元。\n\n"
            "## 待办事项\n\n"
            "| 序号 | 待办事项 | 责任人/责任部门 | 完成时间 | 优先级 | 状态 | 备注 |\n"
            "|---|---|---|---|---|---|---|\n"
            "| 1 | 复核 3000 万口径 | 李四 | 待定 | 中 | 未开始 | 优先级未明示；出处：00:09 李四 |\n\n"
            "## 会议内容\n\n### 价格\n\n会上给出 13 元至 16 元的区间。\n",
            encoding="utf-8")
        rep = me.evaluate(md, src.read_text(encoding="utf-8"))
        check("中文数字不算编造", rep["metrics"]["invented_numbers"] == 0,
              str(rep["metrics"]["invented_number_list"]))
        check("正常稿判 pass", rep["verdict"] == "pass", str(rep["checks"]))
        check("待办序号不参与数字核对", "1" not in rep["metrics"]["invented_number_list"])

        # 真编造仍要抓：原文没有 99 亿
        md2 = Path(td) / "纪要2.md"
        md2.write_text(md.read_text(encoding="utf-8").replace(
            "会上给出 13 元至 16 元的区间", "会上给出 13 元至 16 元的区间，目标 99 亿"),
            encoding="utf-8")
        rep2 = me.evaluate(md2, src.read_text(encoding="utf-8"))
        check_equal("命中实际编造的数字", rep2["metrics"]["invented_number_list"], ["99"])
        check("编造判 fail", rep2["verdict"] == "fail")

    check_equal("纪要评测自检", me.selftest(), 0)


def test_mcp_options_model():
    print("[10] MCP：options 有类型模型（schema 自描述）")
    import mcp_server as m

    if importlib.util.find_spec("pydantic") is None:
        skip("未安装 pydantic（uv sync --extra mcp）")
        return
    from pydantic import ValidationError

    # 模型字段数必须与命令行映射表一致，否则漏字段会静默丢弃参数
    check("字段数与白名单一致",
          len(m.TranscribeOptions.model_fields) == len(m._ALLOWED_OPTIONS))
    check("所有字段都有映射",
          set(m.TranscribeOptions.model_fields) == set(m._BOOL_FLAGS) | set(m._VALUE_FLAGS))

    # 枚举必须收敛，否则 agent 传错值要到运行时才发现
    schema = m.TranscribeOptions.model_json_schema()
    asr = schema["properties"]["asr_engine"]
    enum_vals = next((x["enum"] for x in asr.get("anyOf", []) if "enum" in x), None)
    check("asr_engine 枚举进 schema", enum_vals == ["qwen", "aed", "auto", "cloud"], str(enum_vals))
    check("禁止额外字段", schema.get("additionalProperties") is False)

    # 拼错的键在模型层被拒
    try:
        m.TranscribeOptions(拼错的键=True)
        check("模型拒绝未知字段", False)
    except ValidationError as exc:
        check("模型拒绝未知字段", any(e["type"] == "extra_forbidden"
              and e["loc"] == ("拼错的键",) for e in exc.errors()), exc)

    # to_cli 只保留显式设置项：不传与传 False 必须区分开
    check("空模型不产生参数", m.TranscribeOptions().to_cli() == {})
    check("显式 True 产生参数", m.TranscribeOptions(meeting=True).to_cli() == {"meeting": True})
    check("显式 False 不产生参数", m.TranscribeOptions(meeting=False).to_cli() == {})
    check("带值参数保留", m.TranscribeOptions(num_speakers=2).to_cli() == {"num_speakers": 2})
    cloud = m.TranscribeOptions(asr_engine="cloud", cloud_model="understanding")
    command = m.build_cmd("a.wav", cloud.to_cli())
    check_equal("MCP 显式指定 Understanding", command[command.index("--cloud-model") + 1], "understanding")
    try:
        m.TranscribeOptions(asr_engine="cloud", cloud_model="message")
        check("已移除云端模型不可提交", False)
    except ValidationError as exc:
        check("已移除云端模型不可提交", any(e["type"] == "literal_error" and
              e["loc"] == ("cloud_model",) for e in exc.errors()), exc)
    review = m.TranscribeOptions(meeting=True, asr_engine="qwen", reconcile_overlap=True)
    check("抢话校对开关透传", "--reconcile-overlap" in m.build_cmd("a.wav", review.to_cli()))

    # 互斥组合必须在提交时拒绝。否则 transcribe_start 已返回 job_id，
    # agent 要轮询到 failed 才知道参数错，而原因埋在 run.log 里。
    for kw, label in (
        ({"auto_separate": True, "no_separate": True}, "分离选项互斥"),
        ({"meeting": True, "no_diarize": True}, "meeting 与 no_diarize 互斥"),
        ({"reconcile_overlap": True}, "非会议拒绝抢话校对"),
        ({"asr_engine": "qwen", "cloud_model": "omni"}, "本地引擎不接受云端模型"),
        ({"meeting": True, "reconcile_overlap": True, "asr_engine": "cloud"}, "云端拒绝抢话校对"),
        ({"meeting": True, "reconcile_overlap": True, "split_channels": True}, "分声道拒绝抢话校对"),
        ({"min_speakers": 5, "max_speakers": 2}, "min>max 被拒"),
        ({"num_speakers": 2, "min_speakers": 1}, "num 与区间同时给被拒"),
    ):
        try:
            m.TranscribeOptions(**kw)
            check(label, False, str(kw))
        except ValidationError as exc:
            check(label, any(e["type"] == "value_error" and any(k in e["msg"] for k in kw)
                             for e in exc.errors()), exc)
    # 合法组合不能被误伤
    check("meeting + num_speakers 合法",
          m.TranscribeOptions(meeting=True, num_speakers=2).to_cli()
          == {"meeting": True, "num_speakers": 2})
    check("min/max 区间合法",
          m.TranscribeOptions(min_speakers=2, max_speakers=4).to_cli()
          == {"min_speakers": 2, "max_speakers": 4})


def _ann(annotations, *names):
    """跨 SDK 版本取注解字段。

    1.x 的 ToolAnnotations 用 camelCase（readOnlyHint），2.x 改成 snake_case
    （read_only_hint）；工具对象自身的 output_schema / parameters 两个版本同名。
    按给定顺序试，与 tests/test_mcp_e2e.py 的 attr() 同一套约定。
    """
    for n in names:
        if hasattr(annotations, n):
            return getattr(annotations, n)
    raise AttributeError(f"{type(annotations).__name__} 没有这些属性：{names}")


def _has_mcp_sdk():
    """CI 的最小 job 不装 mcp；没有它就跳过需要起 server 的用例，而不是报 FAIL。"""
    try:
        import mcp  # noqa: F401
        return True
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise
        return False


def test_mcp_tool_contracts():
    print("[11] MCP：工具契约面（schema / 注解 / 描述）")
    import mcp_server as m

    if not _has_mcp_sdk():
        skip("未安装 mcp SDK（uv sync --extra mcp）")
        return

    server = m.build_server()
    tools = server._tool_manager.list_tools()
    check("工具数 10 个", len(tools) == 10, str(len(tools)))

    names = {t.name for t in tools}
    check("含纪要导出工具", "export_minutes" in names)
    check("含纪要评测工具", "eval_minutes" in names)

    # 每个工具都必须有 outputSchema 与注解——这是 agent 能可靠消费的前提
    no_schema = [t.name for t in tools if not t.output_schema]
    no_ann = [t.name for t in tools if not t.annotations]
    check("全部工具都有 outputSchema", not no_schema, str(no_schema))
    check("全部工具都有 annotations", not no_ann, str(no_ann))

    # 只读工具必须标 readOnlyHint，写工具不能误标
    by_name = {t.name: t for t in tools}
    readonly = {"transcribe_status", "transcribe_result", "transcribe_list",
                "search_meetings", "eval_minutes"}
    for n in readonly:
        check(f"{n} 标为只读",
              _ann(by_name[n].annotations, "readOnlyHint", "read_only_hint") is True)
    check("transcribe_cancel 标为破坏性",
          _ann(by_name["transcribe_cancel"].annotations,
               "destructiveHint", "destructive_hint") is True)
    check("transcribe_start 标为幂等",
          _ann(by_name["transcribe_start"].annotations,
               "idempotentHint", "idempotent_hint") is True)

    # 描述必须够长且写明「何时不用」——短描述是 agent 选错工具的主因
    short = [(t.name, len(t.description or "")) for t in tools if len(t.description or "") < 100]
    check("描述均超过 100 字符", not short, str(short))
    lacks_when_not = [t.name for t in tools if "何时不用" not in (t.description or "")]
    check("描述都写了何时不用", not lacks_when_not, str(lacks_when_not))

    # transcribe_start 的 options 必须展开成完整字段定义，而不是裸 dict
    ts = by_name["transcribe_start"]
    defs = ts.parameters.get("$defs") or {}
    opts = defs.get("TranscribeOptions") or {}
    props = opts.get("properties") or {}
    check("GPU 与自动分离可显式设置", {"require_gpu", "auto_separate"} <= set(props))
    check("options 展开为具名字段", len(props) == 26 and "cloud_model" in props
          and props["reconcile_overlap"]["default"] is False,
          str(len(opts.get("properties") or {})))
    check("options 禁止额外字段", opts.get("additionalProperties") is False)


def test_mcp_result_pagination_note():
    print("[12] MCP：分页语义（has_more 与不可截断提示）")
    import mcp_server as m

    if not _has_mcp_sdk():
        skip("未安装 mcp SDK（uv sync --extra mcp）")
        return

    with tempfile.TemporaryDirectory() as td:
        jobs = Path(td) / "jobs"
        src = Path(td) / "m.wav"
        src.write_bytes(b"x" * 2000)
        out = Path(td) / "out"
        (out / "m").mkdir(parents=True)
        lines = [{"spk": 1, "spk_name": "甲", "start_ms": i * 1000,
                  "end_ms": i * 1000 + 900, "text": f"第{i}句"} for i in range(250)]
        (out / "m" / "转写结果-m.json").write_text(
            json.dumps({"lines": lines, "speakers": ["甲"]}, ensure_ascii=False),
            encoding="utf-8")
        jdir = jobs / "job1"
        jdir.mkdir(parents=True)
        (jdir / "job.json").write_text(json.dumps({
            "job_id": "job1", "status": "completed", "source": str(src),
            "output": str(out), "created_at": "2026-11-26 10:00:00",
        }, ensure_ascii=False), encoding="utf-8")

        old = m.JOBS_DIR
        m.JOBS_DIR = jobs
        try:
            server = m.build_server()
            fn = server._tool_manager.get_tool("transcribe_result").fn
            r1 = fn("job1")                      # 默认 200 段，总量 250
            check("首页标记 has_more", r1.has_more is True)
            check("首页给 next_offset", r1.next_offset == 200, str(r1.next_offset))
            check("首页提示未拉完", "未拉完" in r1.note or "还有" in r1.note, r1.note)
            check("首页提示不要断言未讨论", "未讨论" in r1.note, r1.note)
            r2 = fn("job1", offset=200)
            check("末页 has_more 为假", r2.has_more is False)
            check("末页无 next_offset", r2.next_offset is None)
            check("末页提示可总结", "可以基于" in r2.note, r2.note)
            check("总段数正确", r2.total == 250, str(r2.total))
            check_equal("两页按序完整还原所有段落", r1.segments + r2.segments, lines)
            check("首页和末页切分位置正确", len(r1.segments) == 200 and r2.offset == 200)
        finally:
            m.JOBS_DIR = old


def test_mcp_status_longpoll():
    print("[13] MCP：状态查询有界长轮询")
    import asyncio
    import mcp_server as m

    if not _has_mcp_sdk():
        skip("未安装 mcp SDK（uv sync --extra mcp）")
        return

    with tempfile.TemporaryDirectory() as td:
        jobs = Path(td) / "jobs"
        jdir = jobs / "j2"
        jdir.mkdir(parents=True)
        (jdir / "job.json").write_text(json.dumps({
            "job_id": "j2", "status": "completed", "source": "a.wav",
            "created_at": "2026-11-26 10:00:00", "finished_at": "2026-11-26 10:01:00",
            "exit_code": 0}, ensure_ascii=False), encoding="utf-8")

        old = m.JOBS_DIR
        m.JOBS_DIR = jobs
        try:
            server = m.build_server()
            fn = server._tool_manager.get_tool("transcribe_status").fn
            # 已完成的任务应立即返回，不该等满整个等待窗口
            from types import SimpleNamespace
            # 已完成的任务无需等待，另外用进行中的任务核对等待上限。
            clock = 0.0

            async def advance(delay):
                nonlocal clock
                if not 0 < delay <= 1 or clock >= 25:
                    raise AssertionError(f"轮询等待越界：{clock} + {delay}")
                clock += delay

            with patch.object(m, "time", SimpleNamespace(monotonic=lambda: clock)), \
                    patch.object(m, "asyncio", SimpleNamespace(sleep=advance)):
                r = asyncio.run(fn("j2", wait_seconds=60))
                check("终态立即返回", r.status == "completed" and r.waited_seconds == clock == 0, r)
                with patch.object(m, "job_status", return_value={"job_id": "j2", "status": "running"}):
                    r2 = asyncio.run(fn("j2", wait_seconds=99999))
                    check("运行中等待被夹紧", 0 < m.WAIT_SECONDS_MAX <= 25
                          and clock == r2.waited_seconds == m.WAIT_SECONDS_MAX, r2)
            # 不存在的任务必须报错而不是返回空壳
            try:
                asyncio.run(fn("nope"))
                check("未知任务报错", False)
            except ValueError as exc:
                check("未知任务报错", "没有这个任务：nope" in str(exc), exc)
        finally:
            m.JOBS_DIR = old


def test_mcp_resources():
    print("[14] MCP：成稿资源模板")
    import mcp_server as m
    if not _has_mcp_sdk():
        skip("未安装 mcp SDK（uv sync --extra mcp）")
        return
    server = m.build_server()
    templates = server._resource_manager.list_templates()
    check("三个资源模板", len(templates) == 3, str(len(templates)))
    uris = []
    for t in templates:
        uri = getattr(t, "uri_template", None) or getattr(t, "uriTemplate", "")
        uris.append(str(uri))
    check_equal("资源模板完整路径", set(uris),
                {"meeting://{stem}/" + suffix for suffix in ("transcript", "minutes", "timeline")})


def test_cli_json_contract():
    print("[15] CLI：--json 与退出码契约")
    sys.path.insert(0, str(ROOT))
    import importlib
    import av_to_transcript_and_minutes as av
    importlib.reload(av)

    # 退出码分区必须稳定且互不相同
    codes = {av.EXIT_OK, av.EXIT_FAILED, av.EXIT_USAGE,
             av.EXIT_INPUT_MISSING, av.EXIT_CONFLICT}
    check("退出码五档互不相同", len(codes) == 5, str(sorted(codes)))
    check("每档都有建议动作",
          all(c in av.ERROR_HINTS for c in (av.EXIT_USAGE, av.EXIT_INPUT_MISSING,
                                            av.EXIT_CONFLICT, av.EXIT_FAILED)))

    # 用子进程验证真实行为：不模拟，直接跑入口
    import subprocess
    entry = str(ROOT / "av_to_transcript_and_minutes.py")

    def run(*argv):
        return subprocess.run([sys.executable, entry, *argv],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", cwd=str(ROOT), timeout=30, env=dict(os.environ, PYTHONUTF8="1"))

    with tempfile.TemporaryDirectory(prefix="cli_code30_") as td:
        missing = str(Path(td) / "missing.wav")
        unsupported = Path(td) / "input.md"
        unsupported.touch()
        for argv, code in (((missing,), 20), ((str(unsupported), "--meeting", "--no-diarize"), 30),
                           ((str(unsupported),), 2)):
            r = run(*argv, "--json")
            check_equal(f"退出码 {code}", r.returncode, code)
            try:
                payload = json.loads(r.stdout)
            except ValueError:
                check(f"错误 {code} 输出合法 JSON", False, r.stdout[:120])
                continue
            check(f"错误 {code} 标志、代码和提示", payload.get("error") is True
                  and payload.get("code") == code and bool(payload.get("suggestion")), payload)
        r4 = run(missing)
        check("默认模式不进 JSON", r4.returncode == 20 and r4.stdout.strip() == "", r4.stdout[:80])
        check("默认模式错误在 stderr", "不存在" in r4.stderr, r4.stderr[:80])

        sample = Path(td) / "sample.wav"
        sample.touch()
        r = run(str(sample), "--asr-engine", "cloud", "--asr-extra=--cloud-model", "--json")
        check("云端子模型缺值返回参数错误", r.returncode == av.EXIT_USAGE and json.loads(r.stdout)["error"])
        r = run(missing, "--asr-engine", "cloud", "--asr-extra", "--cloud-model=understanding", "--json")
        check("兼容独立传入的旧式等号参数", r.returncode == av.EXIT_INPUT_MISSING)
        for flags in (["--cloud-chunked"], ["--cloud-model", "message"],
                      ["--asr-extra=--cloud-model=message"], ["--asr-extra=--cloud-chunked"]):
            r = run(str(sample), "--asr-engine", "cloud", *flags, "--json")
            check("真实 CLI 拒绝已移除参数", r.returncode == av.EXIT_USAGE, flags)
        r = run("--watch", td, "--asr-engine", "cloud", "--cloud-url",
                "https://example.invalid/a?Signature=fixture-secret", "--json")
        check("禁止监视模式重复使用签名链接且日志不泄露", r.returncode == av.EXIT_CONFLICT
              and "fixture-secret" not in r.stdout + r.stderr)

    # --watch 模式下 --json 不该透传给子进程，否则每个子进程各自往 stdout 打 JSON。
    # 截获投递入口，检查实际参数，不进入常驻循环。
    with patch.object(sys, "argv", [entry, "--watch", str(ROOT), "--json", "--meeting"]), \
            patch.object(av, "watch_dir", return_value=0) as watch:
        check("watch 分支显式排除 --json", av.main() == 0 and
              watch.call_count == 1 and watch.call_args.args == (ROOT, ["--meeting"]),
              str(watch.call_args))


def test_mcp_minutes_tools():
    print("[16] MCP：纪要导出与评测工具（兼容历史行动项表）")
    import mcp_server as m

    import minutes_quality
    if minutes_quality._skill_dir() is None:
        skip("未安装纪要校验器")
        return
    if not _has_mcp_sdk():
        skip("未安装 mcp SDK（uv sync --extra mcp）")
        return

    server = m.build_server()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "minutes.json"
        sample = Path(td) / "会议纪要.md"
        sample.write_text("""# 会议纪要：试运行

## 会议结论

同意启动试运行。

## 关键决策

- 先上线测试环境。

## 会议内容

### 试运行安排

测试组负责记录结果。

## 待办事项

| 序号 | 待办事项 | 责任人/责任部门 | 完成时间 | 优先级 | 状态 | 备注 |
|---|---|---|---|---|---|---|
| 1 | 记录试运行结果 | 测试组 | 周五 | 中 | 未开始 | 出处：00:10 测试组 |
""", encoding="utf8")
        # 导出：必须真产出 JSON 且计数回填，agent 不必解析 stdout
        fn = server._tool_manager.get_tool("export_minutes").fn
        r = fn(minutes=str(sample), out=str(out))
        check("导出退出码 0", r.exit_code == 0, str(r.exit_code))
        check("导出文件存在", r.exported and out.is_file())
        payload = json.loads(out.read_text(encoding="utf-8"))
        check("待办和决策计数准确", r.action_items == len(payload["action_items"]) == 1
              and r.decisions == len(payload["decisions"]) == 1, payload)
        check("节数已回填", r.sections == len(payload["sections"]) > 0, r.sections)

        ev = server._tool_manager.get_tool("eval_minutes").fn
        source = Path(td) / "原文.md"
        source.write_text("[00:10] 测试组：先上线测试环境，测试组负责记录试运行结果。", encoding="utf8")
        r2 = ev(minutes=str(sample), source=str(source), gate=True)
        check("正常稿门禁通过", r2.exit_code == 0 and r2.verdict == "pass" and not r2.failed_checks, r2)
        check("评测给 metrics", r2.metrics.get("owner_groundedness") == 1)
        check("评测列 unjudged", len(r2.unjudged) >= 3, str(len(r2.unjudged)))
        sample.write_text(sample.read_text(encoding="utf8").replace("同意启动试运行。", "试运行预算为 777 万元。"),
                          encoding="utf8")
        for gate in (False, True):
            bad = ev(minutes=str(sample), source=str(source), gate=gate)
            check(f"编造数字判 fail，gate={gate} 时退出码 {int(gate)}", bad.verdict == "fail"
                  and "invented_numbers" in bad.failed_checks and bad.exit_code == int(gate), bad)

        # 缺 source 必须明确报错，不能悄悄算出错误指标
        try:
            ev(minutes=str(sample))
            check("缺 source 被拒", False)
        except ValueError as exc:
            check("缺 source 被拒", "需要 source" in str(exc), exc)


def test_mcp_artifact_lookup():
    print("[17] MCP：产物定位（job_id / 素材名 / 泳道图固定名）")
    import mcp_server as m

    with tempfile.TemporaryDirectory() as td:
        jobs = Path(td) / "jobs"
        out = Path(td) / "out"
        # 两个 job，各自的 timeline.html 同名——这是最容易张冠李戴的场景
        for jid, stem in (("jobA", "alpha"), ("jobB", "beta")):
            jd = jobs / jid
            jd.mkdir(parents=True)
            (jd / "job.json").write_text(json.dumps({
                "job_id": jid, "status": "completed",
                "source": str(out / stem / f"{stem}.wav"),
                "output": str(out), "created_at": "2026-11-26 10:00:00",
            }, ensure_ascii=False), encoding="utf-8")
            (jd / "timeline.html").write_text(f"<div>{jid}</div>", encoding="utf-8")
            (out / stem).mkdir(parents=True)
            (out / stem / f"会议原文-{stem}.md").write_text(f"# {stem}\n", encoding="utf-8")

        old = m.JOBS_DIR
        m.JOBS_DIR = jobs
        try:
            # 用 job_id 必须命中自己的那份，不能被遍历顺序带偏
            pa = m._find_artifact("jobA", ("时间轴", "timeline"), (".html",))
            pb = m._find_artifact("jobB", ("时间轴", "timeline"), (".html",))
            check("job_id 定位泳道图 A", pa and "jobA" in pa.read_text(encoding="utf-8"),
                  str(pa))
            check("job_id 定位泳道图 B", pb and "jobB" in pb.read_text(encoding="utf-8"),
                  str(pb))
            # 固定文件名 timeline.html 也要认（render_timeline 默认就落这个名）
            check("认固定名 timeline.html", pa is not None and pa.name == "timeline.html")
            # 素材名走 output 目录找成稿
            pm = m._find_artifact("alpha", ("会议原文",), (".md",))
            check("素材名定位成稿", pm and pm.name == "会议原文-alpha.md", str(pm))
            # 找不到返回 None，不抛异常
            check("找不到返回 None",
                  m._find_artifact("不存在", ("会议原文",), (".md",)) is None)
        finally:
            m.JOBS_DIR = old


def test_readable_transcript():
    """成稿可读性：时间戳格式、噪声过滤、发言块合并、短插话内联。

    这组函数决定成稿版面，出错不会崩、只会让稿子变难看或丢内容，
    所以每条规则都单独断言具体取值。
    """
    print("[新] 会议原文可读性：时间戳 / 噪声 / 合并 / 插话内联")
    import av_to_transcript_and_minutes as pipe

    # 规则 1：时间戳不足 1 小时不带小时位，超过则带——旧实现只取分钟，2 小时印成 [112:09]
    check("时间戳 0ms", pipe._fmt_ts(0) == "00:00", pipe._fmt_ts(0))
    check("时间戳 59s", pipe._fmt_ts(59_000) == "00:59", pipe._fmt_ts(59_000))
    check("时间戳 59:59", pipe._fmt_ts(3_599_000) == "59:59", pipe._fmt_ts(3_599_000))
    check("时间戳 1小时整", pipe._fmt_ts(3_600_000) == "1:00:00", pipe._fmt_ts(3_600_000))
    check("时间戳 1:52:09", pipe._fmt_ts(6_729_000) == "1:52:09", pipe._fmt_ts(6_729_000))

    # 规则 2：噪声判定只抓整块，不误伤正常短句
    for noise in ("嗯。", "啊，", "うん。", "네.", "Ừ.", "# Ah # ah.", "那么。", "就是。", "。"):
        check(f"判为噪声 {noise!r}", pipe.is_noise_text(noise), noise)
    for real in ("我问的不是这个问题。", "hello world.", "这个 API 要改。",
                 "OK，那就这样。", "对股权质押。", "好的，我同意。"):
        check(f"不判噪声 {real!r}", not pipe.is_noise_text(real), real)

    # 规则 3：句首语气词删掉，句中语气词保留（「好啊，我们走」删了会改语义）
    check("删句首语气词", pipe.strip_fillers("啊，他联系了我。") == "他联系了我。",
          pipe.strip_fillers("啊，他联系了我。"))
    check("删子句首语气词", pipe.strip_fillers("他说。嗯，然后走了。") == "他说。然后走了。",
          pipe.strip_fillers("他说。嗯，然后走了。"))
    check("保留句中语气词", pipe.strip_fillers("这个方案啊，需要确认。") == "这个方案啊，需要确认。",
          pipe.strip_fillers("这个方案啊，需要确认。"))
    check("保留感叹语气词", pipe.strip_fillers("好啊，我们走。") == "好啊，我们走。",
          pipe.strip_fillers("好啊，我们走。"))

    # 规则 4：同一人、间隔 ≤TURN_MERGE_GAP_MS(2500) 合并成一块；超过则断块
    def mk(spk, s, e, t):
        return {"spk": spk, "spk_name": None, "start_ms": s, "end_ms": e, "text": t}

    gap = pipe.TURN_MERGE_GAP_MS
    turns = pipe.build_turns([mk(0, 0, 1000, "第一句。"), mk(0, 1000 + gap - 500, 3000 + gap, "第二句。")])
    check("同人阈值内合并", len(turns) == 1 and turns[0]["text"] == "第一句。第二句。",
          [(t["spk"], t["text"]) for t in turns])
    turns = pipe.build_turns([mk(0, 0, 1000, "第一句。"), mk(0, 1000 + gap + 500, 3000 + gap, "第二句。")])
    check("同人超阈值断块", len(turns) == 2, len(turns))
    turns = pipe.build_turns([mk(0, 0, 1000, "甲说。"), mk(1, 1100, 2000, "乙说。")])
    check("异人不合并", len(turns) == 2, len(turns))

    # 规则 5：异人极短应答内联进前一段，且前后是同一个人
    turns = pipe.build_turns([
        mk(0, 0, 5000, "长发言内容比较长。"), mk(1, 5000, 5600, "嗯。"),
        mk(0, 5700, 9000, "继续说。")])
    check("插话内联进前一段", len(turns) == 1, len(turns))
    check("内联保留归属", "〔说话人1：嗯。〕" in turns[0]["text"], turns[0]["text"])
    check("内联计数", turns[0]["inline"] == 1, turns[0]["inline"])
    # 反例：后一段不是前一个人的话（真换人了），不能内联
    turns = pipe.build_turns([
        mk(0, 0, 5000, "长发言内容比较长。"), mk(1, 5000, 5600, "嗯。"),
        mk(1, 5700, 9000, "我接着说。")])
    check("换人时不内联", len(turns) == 2, len(turns))
    # 反例：被打断的半句（带逗号、话没说完）不是应答，必须独立保留
    turns = pipe.build_turns([
        mk(0, 0, 5000, "长发言内容比较长。"), mk(1, 5000, 5600, "但是呢，他们两。"),
        mk(0, 5700, 9000, "继续说。")])
    check("带逗号的半句不内联", len(turns) == 3, [(t["spk"], t["text"]) for t in turns])
    check("半句原样保留", turns[1]["text"] == "但是呢，他们两。", turns[1]["text"])

    # 规则 6：切段不切断内联括号（否则成稿出现孤立的「〕」）
    sents = pipe._split_sentences("前一句。〔说话人0：嗯。〕后一句。")
    check("内联括号不被切断", all(s.count("〔") == s.count("〕") for s in sents), sents)
    check("切点落在括号之后", sents == ["前一句。", "〔说话人0：嗯。〕后一句。"], sents)

    # 规则 7：meeting_md 首行形态保持 `[mm:ss] 名字：文本`——纪要校验器按它抓归属
    payload = {"lines": [mk(0, 0, 1000, "问了。"), mk(1, 2000, 3000, "答了。")],
               "overlaps": []}
    md = pipe.meeting_md(payload, "x")
    check("首行时间戳+名字+冒号", "[00:00] 说话人0：问了。" in md, md[:120])
    check("第二条发言保时间戳", "[00:02] 说话人1：答了。" in md, md[:160])
    # raw 开关：外语幻觉与逐句粒度都要保留
    noisy = {"lines": [mk(0, 0, 1000, "问了。"), mk(1, 2000, 3000, "うん。")], "overlaps": []}
    readable = pipe.meeting_md(noisy, "y")
    raw_md = pipe.meeting_md(noisy, "y", drop_noise=False, merge_gap_ms=0)
    check("默认丢外语幻觉", "うん。" not in readable, readable[-80:])
    check("raw 模式保留外语幻觉", "うん。" in raw_md, raw_md[-80:])
    # 纯语气应答有归属意义：能内联就内联，不当噪声丢掉
    filler = {"lines": [mk(0, 0, 5000, "长发言。"), mk(1, 5000, 5600, "嗯。"),
                        mk(0, 5700, 9000, "接着说。")], "overlaps": []}
    md2 = pipe.meeting_md(filler, "z")
    check("纯语气应答内联保留", "〔说话人1：嗯。〕" in md2, md2[-160:])


def test_strip_minutes_sources():
    """出处剥离：决策锚点与备注前缀都要删掉，且不能伤到说明文字与表格结构。"""
    print("[20] 出处剥离：决策锚点与待办备注前缀")
    import strip_minutes_sources as strip

    # 决策句末锚点：三种括号写法都要剥，正文原样保留
    check_equal("中文括号锚点剥离",
          strip.strip_decision_text("决定采用方案 A。（出处：1:09:10「全员考核」）"),
          "决定采用方案 A。")
    check_equal("无括号锚点剥离",
          strip.strip_decision_text("决定采用方案 A。出处：00:35 张三"),
          "决定采用方案 A。")
    check_equal("无锚点不动", strip.strip_decision_text("决定采用方案 A。"), "决定采用方案 A。")

    # 备注只删到第一个分号，说明里的分号不能误伤
    check_equal("备注前缀剥离", strip.strip_note_text("出处：00:35 张三；周五前给"), "周五前给")
    check_equal("说明内分号保留", strip.strip_note_text("出处：00:35 张三；A；B"), "A；B")
    # 前导空白必须补回：表格单元格 split 后带空格，吃掉会让竖线贴住文字
    check_equal("备注前导空白保留", strip.strip_note_text(" 出处：00:35 张三；说明"), " 说明")

    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "in.md", Path(td) / "out.md"
        src.write_text(
            "## 关键决策\n\n"
            "**决定采用方案 A。** 说明。（出处：1:09:10「全员考核」）\n\n"
            "## 待办事项\n\n"
            "| 序号 | 待办事项 | 责任人 | 完成时间 | 优先级 | 状态 | 备注 |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| 1 | 交材料 | 张三 | 2026-12-10 | 高 | 未开始 | 出处：00:35 张三；周五前给 |\n",
            encoding="utf-8")
        res = strip.strip_any(src, dst)
        text = dst.read_text(encoding="utf-8")
        check_equal("决策锚点数", res["decisions"], 1)
        check_equal("备注前缀数", res["notes"], 1)
        check("全文无出处残留", text.count("出处") == 0, f"残留 {text.count('出处')} 处")
        check("备注说明保留", "周五前给" in text)
        check_equal("表格列数不变", text.splitlines()[-1].count("|"), 8)


def test_clean_delivered_minutes():
    """管线收尾清洗：出处被剥离，长引文只告警不改写，md 稿不动。"""
    print("[21] 管线收尾：交付稿自动清洗")
    import av_to_transcript_and_minutes as pipe
    import strip_minutes_sources as strip

    with tempfile.TemporaryDirectory() as td:
        docx_path = Path(td) / "会议纪要-x.docx"
        if importlib.util.find_spec("docx") is None:
            skip("未安装 python-docx")
            return
        from docx import Document
        d = Document()
        d.add_paragraph("决定采用方案 A。（出处：1:09:10「全员考核」）")
        d.add_paragraph("会议指出，「你这里边说是对的了，就是说这个是对的，这就是工资部分嘛」。")
        t = d.add_table(rows=2, cols=7)
        row = ["1", "交材料", "张三", "待定", "高", "未开始",
               "出处：00:35 张三；周五前给"]
        for i, v in enumerate(row):
            t.rows[1].cells[i].text = v
        d.save(str(docx_path))

        pipe._clean_delivered_minutes(docx_path)
        after = Document(str(docx_path))
        text = "\n".join(p.text for p in after.paragraphs)
        table_text = "\n".join(c.text for r in after.tables[0].rows for c in r.cells)
        check("收尾：出处已剥离", "出处" not in text and "出处" not in table_text)
        check("收尾：备注说明保留", "周五前给" in table_text)
        # 长引文不自动改写——脚本做不了语义判断，改了会歪曲原意
        check("收尾：长引文保留待人工", "你这里边说是对的了" in text)

        # md 稿不动：它是校验器的输入，剥了出处会让溯源全失效
        md_path = Path(td) / "会议纪要-y.md"
        md_path.write_text("决定采用方案 A。（出处：1:09:10「全员考核」）\n",
                           encoding="utf-8")
        pipe._clean_delivered_minutes(md_path)
        check("收尾：md 稿不动",
              "出处" in md_path.read_text(encoding="utf-8"))


def test_check_minutes_dup():
    """跨节重复检测：整句被复述要抓到，不同内容不能误报。"""
    print("[22] 纪要跨节重复检测")
    import check_minutes_dup as dup

    short = "决定成立绩效考核组，落在综合办公室"
    long = "会议决定成立绩效考核组，落在综合办公室，组长由该办公室负责人担任"
    other = "决定业务员提成按80%当年发放"

    # 重复的典型形态是「决策句是内容句的子集」，containment 应接近 1
    check("短句被长句包含", dup.similarity(short, long) > 0.9,
          f"sim={dup.similarity(short, long):.2f}")
    check("不同事低分", dup.similarity(short, other) < 0.3,
          f"sim={dup.similarity(short, other):.2f}")
    check("空串不崩", dup.similarity("", short) == 0.0)
    # 同义改写换了主谓，读者不觉得读了两遍，不该判重复
    check("同义改写不判重复",
          dup.similarity(short, "决定设立绩效考核组，放在综合办公室") < dup.SIM_THRESHOLD)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dup.md"
        p.write_text(
            "# 纪要\n\n## 关键决策\n\n"
            "**决定成立绩效考核组，落在综合办公室，组长由该办公室负责人担任。**\n\n"
            "## 会议内容\n\n"
            "会议决定成立绩效考核组，落在综合办公室，组长由该办公室负责人担任。\n",
            encoding="utf-8")
        dups = dup.find_dups(dup.read_any(p))
        check("跨节重复被抓", len(dups) >= 1, f"dups={len(dups)}")
        check("重复相似度高", all(d["sim"] >= dup.SIM_THRESHOLD for d in dups))

        p2 = Path(td) / "ok.md"
        p2.write_text(
            "# 纪要\n\n## 关键决策\n\n"
            "**决定成立绩效考核组，落在综合办公室，组长由该办公室负责人担任。**\n\n"
            "## 会议内容\n\n"
            "现行薪酬由固定工资、绩效工资、提成工资与分红等部分组成。\n",
            encoding="utf-8")
        check("不同内容不误报", dup.find_dups(dup.read_any(p2)) == [])


def test_shared_rules_check():
    """两仓 AGENTS.md 共享规则段：漂移必须被抓住，修复后必须一致。

    对应规则：两仓共用的规则（PR 流程/门禁/版本/同步）只能有一份真相源，
    技能仓写、管线仓同步。这条是「规则 4 —— 机检代替模型记忆」的落地。
    """
    print("[24] 两仓 AGENTS.md 共享规则段机检")
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_shared_rules as sr

    # 规则一：无标记时能插到锚点之后，且不破坏仓特有内容
    doc = "# 规则\n\n通用规则见全局 `~/.codex/AGENTS.md`。\n\n## 仓特有\n\n内容。\n"
    body = "\n## 共享\n\n规则正文。\n"
    filled = sr.replace_shared(doc, body)
    check("无标记可插入", filled is not None and sr.BEGIN in filled)
    check("插入不丢仓特有内容", "## 仓特有" in (filled or ""))
    check("可取出共享段", sr.normalize(sr.extract_shared(filled)) == sr.normalize(body))

    # 规则二：漂移必须被发现（内容改了就不相等）
    drifted = filled.replace("规则正文。", "规则被改坏了。")
    check("漂移能被识别",
          sr.normalize(sr.extract_shared(drifted)) != sr.normalize(body))

    # 规则三：--fix 的替换是幂等的，不会重复插入标记
    fixed = sr.replace_shared(drifted, body)
    check("修复后只一份标记", fixed.count(sr.BEGIN) == 1, f"count={fixed.count(sr.BEGIN)}")
    check("修复后内容还原", sr.normalize(sr.extract_shared(fixed)) == sr.normalize(body))

    # 规则四：缺标记与缺锚点都要能识别，不能静默当作一致
    check("缺标记返回 None", sr.extract_shared("# 无标记\n") is None)
    check("缺锚点无法插入", sr.replace_shared("# 没有锚点\n", body) is None)
    check("CRLF 不比出假差异",
          sr.normalize("\r\n## 共享\r\n\r\n规则正文。\r\n") == sr.normalize(body))

    # 规则五：机检自身要能跑通（--selftest 全绿），否则规则等于没检
    check("机检自检通过", sr.selftest() == 0)


def test_worker_timeout():
    """常驻 worker 卡死必须超时回退，不能无声挂住整批。"""
    print("[23] 常驻转写进程：卡死超时与回退")
    import av_to_transcript_and_minutes as pipe

    with tempfile.TemporaryDirectory() as td:
        # 永远不回话的假 worker
        fake = Path(td) / "fake_worker.py"
        fake.write_text("import sys, time, pathlib\nfor line in sys.stdin:\n"
                        "    pathlib.Path(__file__).with_suffix('.received').write_text(line, encoding='utf-8')\n"
                        "    time.sleep(15)\n", encoding="utf-8")
        audio = Path(td) / "a.wav"
        audio.write_bytes(b"x")   # 时长读不出，走默认估值

        w = pipe.AsrWorker(fake, timeout_s=2.0)
        import time as _t
        t0 = _t.monotonic()
        try:
            res = w.run(audio, [])
        finally:
            elapsed = _t.monotonic() - t0
            released = w.proc is None
            w.close()
        marker = fake.with_suffix(".received")
        check("卡死前子进程确实收到了任务", marker.is_file()
              and json.loads(marker.read_text(encoding="utf-8"))["audio"] == str(audio))
        check("卡死返回 None 交给回退", res is None, str(res))
        check("卡死标记 broken", w.broken)
        check("卡死清理进程引用", released)
        check("超时按设定触发", 1.9 <= elapsed < 10, f"{elapsed:.1f}s")


def test_qwen_oom_safe():
    """Qwen 分支 OOM 拆批：结果顺序不变，非 OOM 异常不吞。"""
    print("[24] Qwen 转写显存兜底")
    sys.path.insert(0, str(ROOT / "skills" / "funasr-transcribe" / "scripts"))
    import qwen_asr as q
    logs = []

    # 正常路径不拆批
    calls = []

    def ok_infer(paths):
        calls.append(len(paths))
        return [{"transcription": p} for p in paths]

    r = q.qwen_transcribe_oom_safe(["a", "b", "c", "d"], ok_infer, logs.append)
    check("正常路径结果完整", [x["transcription"] for x in r] == ["a", "b", "c", "d"])
    check("正常路径只调一次", calls == [4], str(calls))

    # OOM 拆批后顺序不变
    def flaky(paths):
        if len(paths) > 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 4.9 GiB")
        return [{"transcription": p} for p in paths]

    r = q.qwen_transcribe_oom_safe(["a", "b", "c", "d"], flaky, logs.append)
    check("拆批后顺序一致", [x["transcription"] for x in r] == ["a", "b", "c", "d"])

    # 非 OOM 的 RuntimeError 必须原样抛回
    def bad(paths):
        raise RuntimeError("shape mismatch in decoder")

    try:
        q.qwen_transcribe_oom_safe(["a"], bad, logs.append)
        check("非 OOM 异常原样抛出", False, "被吞了")
    except RuntimeError as e:
        check("非 OOM 异常原样抛出", "shape mismatch" in str(e))

    # 单块仍 OOM 要给可读建议
    def always(paths):
        raise RuntimeError("CUDA out of memory")

    try:
        q.qwen_transcribe_oom_safe(["a"], always, logs.append)
        check("单块 OOM 给可读建议", False, "未报错")
    except RuntimeError as e:
        check("单块 OOM 给可读建议", "显存不足" in str(e) and "max-unit" in str(e))


def test_mcp_jobs_prune():
    """MCP 任务目录清理：按数量留最新，日志只留尾部，目录缺失不报错。"""
    print("[25] MCP 任务目录清理")
    import mcp_server as m

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        old_jobs_dir = m.JOBS_DIR
        m.JOBS_DIR = root
        try:
            for i in range(5):
                d = root / f"job{i}"
                d.mkdir()
                (d / "job.json").write_text(
                    json.dumps({"job_id": d.name, "status": "completed",
                                "created_at": f"2026-12-0{i + 1}T00:00:00"}),
                    encoding="utf-8")
                (d / "run.log").write_bytes(b"x" * 300)

            res = m.prune_jobs(keep=2)
            check("按数量删旧任务", res["removed"] == 3, str(res))
            check("保留数正确", res["kept"] == 2)
            check("留下的是最新的",
                  sorted(p.name for p in root.iterdir()) == ["job3", "job4"])

            # 日志截断：留尾部不留头部
            big = root / "job3" / "run.log"
            big.write_bytes(b"A" * 4000 + b"\n" + b"B" * 1000)
            m.trim_run_log(big, 1000)
            check("日志截断到上限内", big.stat().st_size <= 1000)
            check("日志保留尾部", big.read_bytes().endswith(b"B" * 1000))

            # 目录不存在时安全返回
            m.JOBS_DIR = root / "notexist"
            check("目录缺失安全返回",
                  m.prune_jobs(keep=2) == {"removed": 0, "kept": 0, "freed_bytes": 0})
        finally:
            m.JOBS_DIR = old_jobs_dir


def main():
    global passed, failed, skipped
    passed = failed = skipped = 0
    test_manifest_item()
    test_mcp_params()
    test_job_key_idempotent()
    test_cloud_model_routing()
    test_index_parse()
    test_index_search_cn()
    test_timeline_render()
    test_fmt_ts()
    test_minutes_quality()
    test_minutes_discovery()
    test_minutes_eval()
    test_mcp_options_model()
    test_mcp_tool_contracts()
    test_mcp_result_pagination_note()
    test_mcp_status_longpoll()
    test_mcp_resources()
    test_cli_json_contract()
    test_mcp_minutes_tools()
    test_mcp_artifact_lookup()
    test_readable_transcript()
    test_strip_minutes_sources()
    test_clean_delivered_minutes()
    test_check_minutes_dup()
    test_shared_rules_check()
    test_worker_timeout()
    test_qwen_oom_safe()
    test_mcp_jobs_prune()
    test_output_naming()
    print(f"\n合计 {passed + failed}，PASS {passed}，FAIL {failed}，SKIP {skipped} 组")
    return 0 if passed and failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
