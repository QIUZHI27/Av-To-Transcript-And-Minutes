"""从本地已标注的 dialog.wav 构造长会议，强制 CUDA 全程出稿并核对质量。"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_quality_baseline import cer, der
from make_fixtures import DIALOG


def fixture(folder, cycles):
    src = ROOT / ".tmp/fixtures/dialog.wav"
    refs = json.loads(src.with_suffix(".wav.ref.json").read_text(encoding="utf8"))["speakers"]
    path = folder / "meeting.wav"
    turns = []
    with wave.open(str(src)) as f, wave.open(str(path), "wb") as out:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (16000, 2, 1):
            raise ValueError("需要 16kHz 单声道 PCM16 标注素材")
        out.setparams(f.getparams())
        clips = []
        for ref, (speaker, text) in zip(refs, DIALOG, strict=True):
            if speaker != ref["spk"]:
                raise ValueError("dialog 说话人标注与脚本不符")
            f.setpos(ref["start_ms"] * 16)
            clips.append((speaker, text, f.readframes((ref["end_ms"] - ref["start_ms"]) * 16)))
        for i in range(cycles):
            for j in ((0, 1, 2, 3), (2, 0, 3, 1), (0, 3, 2, 1))[i % 3]:
                speaker, text, pcm = clips[j]
                if turns:
                    gap = 320 if turns[-1]["spk"] == speaker else 1200
                    out.writeframesraw(bytes(gap * 32))
                start = out.tell() // 16
                out.writeframesraw(pcm)
                turns.append(dict(spk=speaker, text=text, start_ms=start, end_ms=out.tell() // 16))
    path.with_suffix(".wav.ref.json").write_text(json.dumps({"speakers": turns}, ensure_ascii=False),
                                                 encoding="utf8")
    return path, turns


def run(folder, root, cycles, extra):
    folder.mkdir(parents=True, exist_ok=False)
    path, refs = fixture(folder, cycles)
    output = folder / "output"
    cmd = [sys.executable, str(root / "av_to_transcript_and_minutes.py"), str(path),
           "--meeting", "--require-gpu", "--asr-engine", "qwen", "--diarize-engine", "pyannote",
           "--no-separate", "--force", "--verbose", "-o", str(output)]
    if extra:
        cmd.append("--asr-extra=" + extra)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", AV2M_REQUIRE_GPU="1")
    env.pop("VOICE_ASR_SCRIPT", None)
    with (folder / "run.log").open("wb") as log, (folder / "gpu.csv").open("wb") as stats:
        monitor = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits", "-lms", "100"], stdout=stats)
        try:
            start = time.perf_counter()
            marks = {}
            with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
                def capture():
                    for raw in proc.stdout:
                        log.write(raw)
                        log.flush()
                        for key in ("[4]", "[5]"):
                            if raw.startswith(key.encode()):
                                marks[key] = time.perf_counter() - start

                reader = threading.Thread(target=capture, daemon=True)
                reader.start()
                try:
                    status = proc.wait(timeout=3600)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    raise
                reader.join(timeout=10)
                if status:
                    raise RuntimeError(f"管线退出 {status}，请查看 {log.name}")
            elapsed = time.perf_counter() - start
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf8"))
    item, = manifest["items"]
    runtime = item["runtime"]
    document = output / path.stem / f"会议原文-{path.stem}.docx"
    if (Path(item["source"]).resolve() != path.resolve() or item["status"] != "done"
            or Path(item["work_dir"]).resolve() != document.parent.resolve()
            or manifest["options"]["engine"] != "qwen" or manifest["gpu_check"]["device"] != "cuda:0"
            or runtime["device"] != "cuda:0" or runtime["asr"] != "inference"
            or document not in map(Path, item["artifacts"]) or not document.is_file()):
        raise RuntimeError("未取得完整 GPU 推理与出稿结果")
    from docx import Document
    if not any(p.text.startswith("[") and "：" in p.text for p in Document(document).paragraphs):
        raise RuntimeError("出稿缺少转写正文")
    result, = Path(item["work_dir"]).glob("转写结果*.json")
    payload = json.loads(result.read_text(encoding="utf8"))
    lines = payload["lines"]
    samples = (folder / "gpu.csv").read_text().splitlines()
    if not samples or not all(k in marks for k in ("[4]", "[5]")):
        raise RuntimeError("缺少显存采样或识别阶段时间，无法比较")
    digest = hashlib.sha256(json.dumps(
        [[s["start_ms"], s["end_ms"], s["spk"], s["text"]] for s in lines]
    ).encode()).hexdigest()
    report = dict(audio_s=refs[-1]["end_ms"] / 1000, audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  gpu=manifest["gpu_check"], wall_s=round(elapsed, 3), runtime=runtime,
                  transcription_s=round(marks["[5]"] - marks["[4]"], 3),
                  gpu_peak_mib=max(int(row.split(",")[0]) for row in samples),
                  lines=len(lines), speakers=len({s["spk"] for s in lines}), digest=digest,
                  cer=cer("".join(r["text"] for r in refs), "".join(s["text"] for s in lines)),
                  der=der(refs, lines))
    validate_report(report)
    report_json = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (folder / "report.json").write_text(report_json, encoding="utf8")
    print(report_json)


def validate_report(report):
    if (report["lines"] <= 0 or not report["digest"] or not report["audio_sha256"]
            or report["runtime"].get("asr") != "inference" or report["runtime"].get("device") != "cuda:0"
            or report["gpu"].get("device") != "cuda:0"):
        raise ValueError("报告缺有效推理、输入或转写结果")
    for key in ("cer", "der", "wall_s", "transcription_s"):
        value = report[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"报告缺少有效指标 {key}")
    if not 0 < report["transcription_s"] <= report["wall_s"]:
        raise ValueError("识别计时不在总用时内")


def compare(before, after):
    """通过原始报告复核，无需重跑推理。质量或逐段结果发生变化时返回非零。"""
    old, new = [json.loads((path / "report.json").read_text(encoding="utf8"))
                for path in (before, after)]
    validate_report(old)
    validate_report(new)
    if old["audio_sha256"] != new["audio_sha256"] or old["gpu"] != new["gpu"]:
        raise ValueError("输入或 GPU 环境不一致")
    for key in ("wall_s", "transcription_s"):
        print(f"{key}  {old[key]:.3f} → {new[key]:.3f} s  ({old[key] / new[key]:.2f}x)")
    for key in ("diarization_s", "diarization_peak_mib"):
        if all(key in r["runtime"] for r in (old, new)):
            print(f"{key}  {old['runtime'][key]} → {new['runtime'][key]}")
    for key in ("cer", "der", "lines", "speakers", "gpu_peak_mib"):
        print(f"{key}  {old[key]} → {new[key]}")
    print(f"peak_allocated_mib  {old['runtime']['peak_allocated_mib']} → "
          f"{new['runtime']['peak_allocated_mib']}")
    if (old["speakers"] != new["speakers"] or new["speakers"] != 2 or old["lines"] != new["lines"]
            or new["cer"] > min(0.30, old["cer"])
            or new["der"] > min(0.25, old["der"]) or new["digest"] != old["digest"]):
        raise SystemExit("质量未达标或逐段结果有变化，需检查转写结果")
    print("PASS  两版文字、说话人和起止时间一致，CER / DER 未退化")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", help="新建的测试目录")
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("BEFORE", "AFTER"),
                        help="比较两份已有报告所在目录，不启动 GPU")
    parser.add_argument("--root", type=Path, default=ROOT, help="待测代码根目录")
    parser.add_argument("--cycles", type=int, default=48)
    parser.add_argument("--extra", default="")
    args = parser.parse_args()
    if args.compare:
        if args.folder:
            parser.error("比较时只提供两个已有目录")
        compare(*args.compare)
        sys.exit(0)
    if not args.folder:
        parser.error("需要提供新建目录")
    if args.cycles < 1:
        parser.error("--cycles 须为正数")
    run(args.folder.resolve(), args.root.resolve(), args.cycles, args.extra)
