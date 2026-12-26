#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端回归脚本：一条命令跑完整链路 + 断言产物齐全。

运行: python test_pipeline_e2e.py
默认通过 Windows TTS 合成语音。设置 AV2M_TEST_FIXTURES 可复用 make_fixtures 生成的 single.wav。
设置 AV2M_REQUIRE_GPU=1 时用 NVENC 编码并验证 CUDA 推理。
覆盖：拆轨（无声视频/完整音轨）、人声分离、噪声门、说话人分离转写、文稿排版成 docx。
不改动任何既有产物：全部操作在系统临时目录中进行。
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent


def _find_pipeline() -> pathlib.Path:
    """自动定位链路主脚本（与仓库根脚本同名）"""
    for name in ("av_to_transcript_and_minutes.py",):
        p = SCRIPT_DIR / name
        if p.is_file():
            return p
    sys.exit("找不到链路主脚本（av_to_transcript_and_minutes.py）")


PIPELINE = _find_pipeline()

fails = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name} {detail}")
        fails.append(name)


def make_tts_video(work: pathlib.Path) -> pathlib.Path:
    fixtures = os.environ.get("AV2M_TEST_FIXTURES")
    if fixtures:
        wav = pathlib.Path(fixtures) / "single.wav"
        if not wav.is_file():
            raise FileNotFoundError(wav)
    else:
        wav = work / "voice.wav"
        ps = work / "tts.ps1"
        ps.write_text(
            "$ErrorActionPreference = 'Stop'\n"
            "Add-Type -AssemblyName System.Speech\n"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
            "$s.SelectVoice('Microsoft Huihui Desktop')\n"
            "$s.SetOutputToWaveFile($args[0])\n"
            "$s.Speak('今天天气很好，我们一起出门散步吧。')\n"
            "$s.Dispose()\n", encoding="utf-8-sig")
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-File", str(ps), str(wav)], check=True, timeout=60)
    video = work / "e2e_test.mp4"
    encoder = "h264_nvenc" if os.environ.get("AV2M_REQUIRE_GPU") == "1" else "libx264"
    print(f"合成视频：{encoder}，语音：{wav.name}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=navy:s=320x240",
                    "-i", str(wav), "-c:v", encoder, "-c:a", "aac", "-shortest",
                    str(video)], check=True, timeout=60)
    return video


def run_pipeline(video, out_dir, label, *, skip=False, meeting=False):
    # 用本次响应区分成功、跳过和部分失败。路径或日志中也可能出现“完成 1”。
    env = dict(os.environ, PYTHONUTF8="1", PYANNOTE_METRICS_ENABLED="0")
    env.pop("VOICE_ASR_SCRIPT", None)
    cmd = [sys.executable, str(PIPELINE), str(video), "-o", str(out_dir), "--json",
           "--asr-engine", "qwen", "--hotwords", "", "--replace-file", ""]
    if meeting:
        cmd.append("--meeting")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, timeout=1200)
    before = len(fails)
    check(f"{label}退出码", r.returncode == 0, f"{r.returncode}: {r.stderr[-800:]} {r.stdout[-300:]}")
    if r.returncode:
        return False
    report = json.loads(r.stdout)
    expected = {"completed": int(not skip), "skipped": int(skip), "failed": 0,
                "redocx": 0, "resrt": 0, "novoice": 0, "no_audio_track": 0}
    items = report.get("items") or []
    ok = (report.get("success") is True and report.get("exit_code") == 0
          and report.get("summary") == expected and len(items) == 1
          and items[0].get("status") == ("skip" if skip else "done")
          and pathlib.Path(items[0]["source"]).resolve() == video.resolve()
          and pathlib.Path(items[0]["work_dir"]).resolve() == (out_dir / video.stem).resolve()
          and report["options"]["engine"] == "qwen")
    check(f"{label}仅处理指定素材且状态、计数正确", ok, report.get("summary"))
    if ok:
        runtime = items[0]["runtime"]
        print(f"  {label} 识别={runtime.get('asr')} 设备={runtime.get('device')} "
              f"分离={runtime.get('demucs_backend')}")
        if skip:
            check("跳过时没有再次识别", "asr" not in runtime)
        else:
            check(f"{label}执行识别", runtime.get("asr") == "inference", runtime)
            if not meeting:
                check("首次运行执行分离", runtime.get("demucs_backend") in ("cli", "cuda", "cuda_graph"), runtime)
        if env.get("AV2M_REQUIRE_GPU") == "1":
            check(f"{label} CUDA 实测", (report.get("gpu_check") or {}).get("device") == "cuda:0"
                  and (skip or runtime.get("device") in ("cuda", "cuda:0"))
                  and (skip or meeting or runtime.get("demucs_backend") in ("cuda", "cuda_graph")))
    return len(fails) == before


def check_media(path, kind):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration",
                        "-of", "json", str(path)], capture_output=True, timeout=30)
    info = json.loads(r.stdout) if r.returncode == 0 else {}
    check(f"{path.name} 仅含有效{kind}轨", [s.get("codec_type") for s in info.get("streams", [])] == [kind]
          and float(info["format"]["duration"]) > 0, r.stderr[-200:])


def check_documents(stem_dir, name, keywords, meeting=False):
    from docx import Document
    md = stem_dir / (name + ".md")
    docx = stem_dir / (name + ".docx")
    text = md.read_text(encoding="utf-8") if md.is_file() else ""
    _, _, body = text.partition("\n")
    check(f"{name} 正文命中合成语音", all(kw in body for kw in keywords), body[:120])
    if meeting:
        check("会议原文含时间戳、说话人和发言", re.search(
            r"(?m)^\[(?:\d+:)?\d{2}:[0-5]\d\] [^：\n]+：\S", body), body[:100])
    # 读取实际的 Word 正文，避免把任意 ZIP 或只有标题的文档判为成稿。
    if not docx.is_file():
        check(f"{name} Word 存在", False, docx)
        return
    content = "".join(p.text for p in Document(docx).paragraphs)
    check(f"{name} Word 正文与底稿相符", bool(body.strip())
          and re.sub(r"\s+", "", body) in re.sub(r"\s+", "", content), content[:120])


def main():
    fails.clear()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory(prefix="pipeline_e2e_d_") as td:
        work = pathlib.Path(td)
        out_dir = work / "out"
        video = make_tts_video(work)
        keywords = ("季度目标", "人员安排") if os.environ.get("AV2M_TEST_FIXTURES") else ("天气", "散步")
        stem_dir = out_dir / video.stem
        if run_pipeline(video, out_dir, "首次运行"):
            for name in ("无声视频.mp4", "完整音轨.m4a", "人声.wav", "背景音.wav", "人声_转写用.wav"):
                check_media(stem_dir / name, "video" if name.endswith(".mp4") else "audio")
            check_documents(stem_dir, "转写文稿-e2e_test", keywords)
            run_pipeline(video, out_dir, "幂等重跑", skip=True)
            if run_pipeline(video, out_dir, "会议模式", meeting=True):
                check_documents(stem_dir, "会议原文-e2e_test", keywords, meeting=True)
    if fails:
        sys.exit(f"FAILED: {len(fails)} 项 -> {fails}")
    print("ALL PASS")


if __name__ == "__main__":
    main()
