#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合成带标注的测试素材（回归基线用）。

为什么需要：合成 TTS 素材只能验证"管道不炸"，验不出"转得准不准"。但真实会议录音涉及
业务内容、体积大、版权不明，不适合进仓库。折中做法是把"造素材"变成可复现的脚本：
素材本身不入库（gitignore），拿料方式与人工标注一并固化，谁跑都能得到同一份基线。

产物（默认写 .tmp/fixtures/）：
  dialog.wav        双人交替对话，带 1.2s 静音间隔，用于验说话人分离
  dialog.wav.ref.json   对应的 DER 标注（真实说话人分段）
  overlap.wav       双人抢话（重叠语音），用于验 overlaps 字段
  single.wav        单人连续语音，用于验 CER 与最短路径
  quiet.wav         低信噪（叠白噪），用于验 VAD 与降噪提示
  short.wav / short_control.wav 和各自的 .ref.json   显式 --only short，CUDA 合成短插话及顺序对照

默认四组用 Windows TTS 和音高偏移。短插话用本地 Kokoro 的两种中文音色及 CUDA，
同一批语音分别生成顺序对照和单声道重叠混音。

用法：
  python scripts/make_fixtures.py                 # 生成默认四组到 .tmp/fixtures/
  python scripts/make_fixtures.py --only short --kokoro-dir <模型目录>
  python scripts/make_fixtures.py --out DIR       # 指定输出目录
  python scripts/make_fixtures.py --only dialog   # 只生成一类
  python scripts/make_fixtures.py --check         # 只检查环境依赖是否齐备

依赖：Windows + PowerShell（System.Speech）+ ffmpeg。非 Windows 环境给出提示并跳过，
不报错退出——CI 里 Linux runner 跑单测即可，fixture 生成属本机/本地回归环节。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# 说话人音色配方：音色名 + 语速 + 变调系数。
# 只用中文音色 Huihui：本机另一音色 Zira 是 en-US，念中文直接产出 0 帧（实测）。
# 两个说话人靠"语速 + 变调"拉开：pitch 0.78 让声纹落到 0.15 量级，
# 远低于 0.5 的同人判定阈值，足够让 pyannote 分出两人。
SPEAKERS = {
    "A": {"voice": "Microsoft Huihui Desktop", "rate": 0, "pitch": 1.0},
    "B": {"voice": "Microsoft Huihui Desktop", "rate": -1, "pitch": 0.78},
}

# 对话脚本：(说话人, 文本)。文本用日常工作会议口吻，含数字与专名，顺带能验 ITN 与纠错。
DIALOG = [
    ("A", "第一季度的销售数据已经整理完毕，整体比去年同期增长百分之十五。"),
    ("B", "好的，那华南和华北的情况呢，有没有出现下滑的迹象。"),
    ("A", "其中华东区域的贡献最大，增长达到百分之二十三。"),
    ("B", "另外库存周转率这一块，我也需要重点关注一下。"),
]

OVERLAP_LINES = [
    ("A", "这个方案我建议先在小范围试点，观察两周数据再决定是否全面推。"),
    ("B", "我同意试点，但时间上可能要多留一周，供应链那边反馈准备需要时间。"),
]

SINGLE_TEXT = "今天讨论三件事，第一是季度目标，第二是人员安排，第三是预算调整。"
QUIET_TEXT = "现在测试的是低信噪比场景下的识别稳定性，请仔细听清每一个数字。"

GAP_S = 1.2          # 对话段间静音，给 pyannote 明确的换人边界
SR = 16000


def need(cond, msg):
    if not cond:
        sys.exit(f"[环境不足] {msg}")


def check_env():
    """检查生成素材所需的外部工具，返回 (ok, 原因)"""
    if sys.platform != "win32":
        return False, "System.Speech 仅 Windows 可用"
    if not shutil.which("ffmpeg"):
        return False, "ffmpeg 不在 PATH"
    if not shutil.which("powershell") and not shutil.which("pwsh"):
        return False, "找不到 powershell"
    return True, ""


def ps_exe():
    return shutil.which("pwsh") or shutil.which("powershell")


def tts(text, voice, rate, out_wav: Path):
    """只接受本次生成且有音频帧的 WAV。文本、音色和路径不拼进 PowerShell 代码。"""
    script = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $s.SelectVoice($env:AV2M_TTS_VOICE)
    $s.Rate = [int]$env:AV2M_TTS_RATE
    $s.SetOutputToWaveFile($env:AV2M_TTS_WAV)
    $s.Speak($env:AV2M_TTS_TEXT)
} finally {
    $s.Dispose()
}
"""
    with tempfile.TemporaryDirectory(dir=out_wav.parent) as tmp:
        fresh = Path(tmp).resolve() / "voice.wav"
        env = dict(os.environ, AV2M_TTS_TEXT=text, AV2M_TTS_VOICE=voice,
                   AV2M_TTS_RATE=str(rate), AV2M_TTS_WAV=str(fresh))
        subprocess.run([ps_exe(), "-NoProfile", "-NonInteractive", "-Command", script],
                       env=env, check=True, capture_output=True, timeout=120)
        need(fresh.is_file() and fresh.stat().st_size, f"TTS 未产出 {out_wav.name}")
        need(dur(fresh) > 0.05, f"TTS 产出为空（{out_wav.name}，音色可能不支持该语言）")
        fresh.replace(out_wav)


def pitch_shift(src: Path, dst: Path, factor: float):
    """变调不改时长：rubberband 保持语速，只移动音高，声纹差异更明显"""
    if abs(factor - 1.0) < 1e-6:
        shutil.copyfile(src, dst)
        return
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(src), "-af", f"rubberband=pitch={factor}",
                    "-ar", str(SR), "-ac", "1", str(dst)], check=True, capture_output=True)


def dur(wav: Path) -> float:
    """读音频时长（秒）。

    不用 ffprobe 的 format=duration：rubberband 输出的流式 wav 常缺 header 里的
    时长字段，ffprobe 会返回 "N/A"。按采样数除以采样率算，对任意 wav 都成立。
    """
    import wave
    with wave.open(str(wav), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def concat(parts, out: Path, gap_s: float = GAP_S):
    """把多段 wav 用静音间隔串起来，统一重采样到 16k 单声道"""
    if not parts:
        sys.exit("没有可拼接的片段")
    inputs, filters, chain = [], [], []
    t = 0.0
    for i, p in enumerate(parts):
        inputs += ["-i", str(p)]
        filters.append(f"[{i}:a]aresample={SR},aformat=channel_layouts=mono[s{i}]")
        chain.append(f"[s{i}]")
        t += dur(p)
        if i < len(parts) - 1 and gap_s > 0:
            filters.append(f"anullsrc=r={SR}:cl=mono:d={gap_s}[g{i}]")
            chain.append(f"[g{i}]")
            t += gap_s
    fc = ";".join(filters) + ";" + "".join(chain) + f"concat=n={len(chain)}:v=0:a=1[out]"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + inputs +
                   ["-filter_complex", fc, "-map", "[out]", "-ar", str(SR), "-ac", "1", str(out)],
                   check=True, capture_output=True)
    return t


def build_dialog(outdir: Path):
    """双人交替对话 + DER 标注。标注按实际语速向前偏移，不写死时间。"""
    work = outdir / "_parts"
    work.mkdir(parents=True, exist_ok=True)
    segs, speakers = [], []
    t = 0.0
    for i, (spk, text) in enumerate(DIALOG):
        cfg = SPEAKERS[spk]
        raw = work / f"d{i}_raw.wav"
        tts(text, cfg["voice"], cfg["rate"], raw)
        shifted = work / f"d{i}.wav"
        pitch_shift(raw, shifted, cfg["pitch"])
        segs.append(shifted)
        d = dur(shifted)
        speakers.append({"start_ms": int(t * 1000), "end_ms": int((t + d) * 1000),
                         "spk": spk, "text": text})
        t += d + (GAP_S if i < len(DIALOG) - 1 else 0)
    wav = outdir / "dialog.wav"
    concat(segs, wav)
    ref = outdir / "dialog.wav.ref.json"
    ref.write_text(json.dumps({"speakers": speakers, "text": "".join(t for _, t in DIALOG)},
                              ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return wav, ref


def build_overlap(outdir: Path):
    """第二句延迟 1.5 秒起播。用 OVERLAP_LINES 对照两人文本，不生成精确字级标注。"""
    work = outdir / "_parts"
    work.mkdir(parents=True, exist_ok=True)
    clips = []
    for i, (spk, text) in enumerate(OVERLAP_LINES):
        cfg = SPEAKERS[spk]
        raw = work / f"o{i}_raw.wav"
        tts(text, cfg["voice"], cfg["rate"], raw)
        shifted = work / f"o{i}.wav"
        pitch_shift(raw, shifted, cfg["pitch"])
        clips.append(shifted)
    # 第二句延迟 1.5s 起播，与第一句尾部交叠；再补足尾部静音让交叠区完整
    fc = (f"[0:a]aresample={SR},aformat=channel_layouts=mono[a0];"
          f"[1:a]aresample={SR},aformat=channel_layouts=mono,adelay=1500|1500[a1];"
          f"[a0][a1]amix=inputs=2:duration=longest:normalize=0[out]")
    wav = outdir / "overlap.wav"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(clips[0]), "-i", str(clips[1]),
                    "-filter_complex", fc, "-map", "[out]",
                    "-ar", str(SR), "-ac", "1", str(wav)], check=True, capture_output=True)
    return wav


def build_single(outdir: Path):
    cfg = SPEAKERS["A"]
    raw = outdir / "single.wav"
    tts(SINGLE_TEXT, cfg["voice"], cfg["rate"], raw)
    return raw


def build_quiet(outdir: Path):
    """低信噪素材：叠白噪压到约 8dB SNR，触发降噪提示分支。
    anoisesrc 必须给有限时长（dur=0 无效会直接报错），按语音实际时长传。
    amix 用 duration=first 保证输出长度等于语音长度，不被噪声拉长。"""
    cfg = SPEAKERS["A"]
    raw = outdir / "_parts" / "quiet_raw.wav"
    raw.parent.mkdir(parents=True, exist_ok=True)
    tts(QUIET_TEXT, cfg["voice"], cfg["rate"], raw)
    wav = outdir / "quiet.wav"
    fc = (f"[0:a]aresample={SR},aformat=channel_layouts=mono[sp];"
          f"anoisesrc=d={dur(raw):.3f}:c=white:r={SR}:a=0.06[nz];"
          f"[sp][nz]amix=inputs=2:duration=first:normalize=0[out]")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(raw), "-filter_complex", fc, "-map", "[out]",
                    "-ar", str(SR), "-ac", "1", str(wav)], check=True, capture_output=True)
    return wav


# 每项为场景、主句、另一人的插话、句尾重合毫秒数（None 表示句中）、插话相对音量 dB。
# 两人轮流发起话题，开场各有一段独立发言，供评分时确定身份，不用插话本身猜人。
SHORT_ANCHORS = [
    ("A", "我来说明今天的交付计划，请大家先核对手里的清单。"),
    ("B", "我负责仓库调度，稍后会把运输安排发给各位。"),
]
SHORT_SCENES = [
    ("抢话", "第一批材料已经送到现场，接下来开始安排验收。", "请等一下。", 320, 0),
    ("短回复", "麻烦把新的排班表也发到工作群里。", "收到。", 200, 0),
    ("反对意见", "下午这批货直接装车，今天就可以发走。", "先别发货。", 360, -3),
    ("抢话", "剩下的费用按照上次商定的比例分摊，月底统一结算。", "我补充一句。", 300, 3),
    ("短回复", "订单的数量和送货日期需要再核实一遍。", "明白了。", 220, -3),
    ("反对意见", "我们先把最后一道检查取消，节省一些时间。", "我不同意。", 400, 0),
    ("抢话", "下一项是讨论样品的颜色和包装要求，先看第一张图。", "等一等。", None, 0),
    ("短回复", "明天开会之前把名单打印出来，每个人都发一份。", "好。", None, 3),
    ("反对意见", "这次可以直接按原来的价格签合同，周五安排付款。", "不行。", None, 3),
    ("抢话", "我准备把客户反馈的情况整理成一张表格发给大家。", "让我说完。", None, -3),
    ("短回复", "下周一我们提前半个小时到现场检查设备。", "没问题。", None, 0),
    ("反对意见", "如果大家今天都能确认这个方案，我们就马上执行。", "我反对。", None, 0),
]
SHORT_VOICES = {"A": "zf_001", "B": "zm_010"}


def short_turns():
    turns = list(SHORT_ANCHORS)
    for i, (_, lead, reply, _, _) in enumerate(SHORT_SCENES):
        a, b = ("A", "B") if i % 2 == 0 else ("B", "A")
        turns.extend(((a, lead), (b, reply)))
    return turns


def short_plan(lengths, control=False):
    """时间取自实际合成的有效帧，同一批语音分别排成顺序对照和单声道混音。"""
    turns = short_turns()
    if len(lengths) != len(turns) or any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError("插话素材数量或长度不对")
    rows = []
    for i, ((spk, text), duration) in enumerate(zip(turns, lengths)):
        start = max(r["end_ms"] for r in rows[-2:]) + 1000 if rows else 600
        row = {"spk": spk, "text": text}
        if i >= len(SHORT_ANCHORS) and (i - len(SHORT_ANCHORS)) % 2:
            case = (i - len(SHORT_ANCHORS)) // 2
            kind, _, _, tail, db = SHORT_SCENES[case]
            lead = rows[-1]
            if not 0 < duration <= 2500 < lead["end_ms"] - lead["start_ms"]:
                raise ValueError(f"短插话时长超出设计范围：{text} {duration} ms")
            if not control:
                start = (lead["end_ms"] - min(tail, duration // 2) if tail else
                         (lead["start_ms"] + lead["end_ms"] - duration) // 2)
            row.update(case_id=case + 1, scenario=kind, position="句尾" if tail else "句中", gain_db=db)
        elif i < len(SHORT_ANCHORS):
            row["anchor"] = True
        row.update(start_ms=start, end_ms=start + duration)
        rows.append(row)
    return rows


def build_short(outdir, model_dir):
    """仅显式请求时加载本地 Kokoro。CUDA 合成、重采样、裁静音和混音，标注按采样点生成。"""
    import hashlib
    import torch
    import torchaudio
    import soundfile as sf
    from kokoro import KModel, KPipeline

    need(torch.cuda.is_available(), "合成短插话需要 CUDA")
    repo = "hexgrad/Kokoro-82M-v1.1-zh"
    torch.manual_seed(271828)
    model = KModel(repo_id=repo, config=str(model_dir / "config.json"),
                   model=str(model_dir / "kokoro-v1_1-zh.pth")).to("cuda:0").eval()
    pipeline = KPipeline(lang_code="z", repo_id=repo, model=model)
    print(f"[短插话] {repo} 设备={model.device} {torch.cuda.get_device_name(0)}")
    clips = []
    with torch.inference_mode():
        for spk, text in short_turns():
            voice = str(model_dir / "voices" / (SHORT_VOICES[spk] + ".pt"))
            result, = pipeline(text, voice=voice)
            audio = torchaudio.functional.resample(result.audio.to(model.device), 24000, SR)
            # 10 ms 帧能量去掉合成器的首尾静音，避免两段只有静音相交。
            frames = audio[:audio.numel() // 160 * 160].view(-1, 160)
            rms = frames.square().mean(1).sqrt()
            if not audio.is_cuda or not rms.numel() or not audio.isfinite().all():
                raise ValueError(f"合成语音为空、非有限值或不在 CUDA 上：{text}")
            active = (rms > rms.max() * .04).nonzero().flatten()
            if active.numel() < 8:
                raise ValueError(f"无有效 CUDA 语音：{text}")
            clip = frames[active[0]:active[-1] + 1].flatten()
            clips.append(clip / clip.square().mean().sqrt())
    paths = []
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        for control, name in ((True, "short_control"), (False, "short")):
            rows = short_plan([len(c) // 16 for c in clips], control)
            mix = torch.zeros((max(r["end_ms"] for r in rows) + 600) * 16, device=model.device)
            for i, (row, clip) in enumerate(zip(rows, clips)):
                start, end = row["start_ms"] * 16, row["end_ms"] * 16
                if "case_id" in row and not control:
                    n = min(end, rows[i-1]["end_ms"] * 16) - start
                    if n <= 0:
                        raise ValueError("插话没有交叠")
                    levels = torch.stack([mix[start:start+n], clip[:n]]).unfold(1, 160, 160)
                    simultaneous = (levels.square().mean(-1) > .01).all(dim=0).sum().item() * 10
                    if simultaneous < 80:
                        raise ValueError(f"同时发声不足 80 ms：{row['text']}")
                    row["voiced_overlap_ms"] = simultaneous
                mix[start:end] += clip * (10 ** (row.get("gain_db", 0) / 20))
            wav = Path(tmp) / f"{name}.wav"
            sf.write(wav, (.95 * mix / mix.abs().max()).cpu().numpy(), SR, subtype="PCM_16")
            ref = wav.with_suffix(".wav.ref.json")
            data = {"speakers": rows, "voices": SHORT_VOICES, "control": control,
                    "audio_sha256": hashlib.sha256(wav.read_bytes()).hexdigest()}
            ref.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            paths.extend((wav, ref))
        for path in paths:
            path.replace(outdir / path.name)
    return tuple(outdir / path.name for path in paths)


BUILDERS = {
    "dialog": build_dialog,
    "overlap": build_overlap,
    "single": build_single,
    "quiet": build_quiet,
}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="合成带标注的回归测试素材")
    ap.add_argument("--out", default=".tmp/fixtures", help="输出目录（默认 .tmp/fixtures）")
    ap.add_argument("--only", choices=sorted([*BUILDERS, "short"]), help="只生成某一类")
    ap.add_argument("--kokoro-dir", default=os.environ.get("AV2M_KOKORO_DIR"),
                    help="本地 Kokoro-82M-v1.1-zh 目录，仅 --only short 需要")
    ap.add_argument("--check", action="store_true", help="只检查环境，不生成")
    args = ap.parse_args()

    if args.only == "short":
        if not args.kokoro_dir:
            ap.error("--only short 需要 --kokoro-dir 或 AV2M_KOKORO_DIR")
        model_dir = Path(args.kokoro_dir)
        for file in ("config.json", "kokoro-v1_1-zh.pth", *(f"voices/{v}.pt" for v in SHORT_VOICES.values())):
            need((model_dir / file).is_file() and (model_dir / file).stat().st_size, f"缺少或为空：{file}")
        if args.check:
            import torch
            import torchaudio
            import soundfile
            from kokoro import KModel, KPipeline

            need(torch.cuda.is_available(), "合成短插话需要 CUDA")
            print(f"[环境] 短插话依赖可导入，权重文件齐备，CUDA={torch.cuda.get_device_name(0)}")
            return 0
        outdir = Path(args.out)
        outdir.mkdir(parents=True, exist_ok=True)
        for p in build_short(outdir, model_dir):
            print(f"[生成] {p.name}  {p.stat().st_size} bytes")
        return 0

    ok, why = check_env()
    if args.check or not ok:
        print(f"[环境] {'可用' if ok else '不可用：' + why}")
        return 0   # 非 Windows / 无 ffmpeg 时按约定跳过

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    targets = [args.only] if args.only else list(BUILDERS)
    made = []
    for name in targets:
        r = BUILDERS[name](outdir)
        files = r if isinstance(r, tuple) else (r,)
        for f in files:
            detail = f"{dur(f):.1f}s" if f.suffix == ".wav" else "-"
            print(f"[生成] {f.relative_to(outdir)}  {f.stat().st_size / 1024:.0f} KB  {detail}")
            made.append(f)
    print(f"\n完成：{len(made)} 个文件 → {outdir}")
    print("提示：素材是可复现产物，已 gitignore，不要提交音频本体；标注 ref.json 随素材一起生成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
