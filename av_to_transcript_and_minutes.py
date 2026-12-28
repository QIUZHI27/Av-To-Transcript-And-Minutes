#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""音视频 → 转写文稿 / 结构化总结 全自动批量工具（拆轨 + Demucs 人声分离 + 说话人分离转写 + 规范 docx 排版）

流程（视频与音频通用；默认区分说话人）：
  视频 → 无声视频 + 完整音轨（均无损 copy）；音频输入跳过本环（源即完整音频）
  音频/完整音轨 → 人声.wav + 背景音.wav（Demucs 分离）
  人声 → 文字（默认 --diarize，由云端模型或本地声纹聚类区分说话人）
  文字 → 转写文稿（默认，每4句一段）或 会议原文（--meeting，按时间戳完整转写）
         → 内置 Word 排版；结构化总结由会话内 AI 从会议原文提炼

每个输入产出（同一子目录）：
  无声视频.<原扩展名>           视频流无损提取（仅视频输入）
  完整音轨.<按源音轨编码>       原音轨无损提取（仅视频输入）
  人声.wav / 背景音.wav         从音频中分离出的人声 / 背景音（分离产物）
  人声_转写用.wav               清除静音伪影后供转写的人声（可复现的中间件）
  转写结果.json                 转写结构化结果（说话人分段 / 文本 / 时间戳）
  转写文稿-<名>.md / .docx      转写文稿（默认模式）
  会议原文-<名>.md / .docx      完整原文（--meeting；总结由 AI 从原文提炼，会议场景为「会议纪要-<名>」）

用法：
  python av_to_transcript_and_minutes.py <视频/音频文件或文件夹> [-o 输出目录] [--force] [--no-asr] [--meeting]

常用参数：
  --meeting               产出带说话人与时间戳的会议原文（正式纪要由会话内 AI 提炼）
  --no-diarize            单人素材跳过说话人分离
  --asr-engine cloud      默认 qwen-audio-3.1-asr-flash-filetrans，可手动指定 --cloud-model understanding 或 omni
  --no-separate           纯人声素材跳过 Demucs 分离，直接转写（更快）
  --names "0=张三,1=李四"  固定说话人姓名（先听一段确认谁是谁）
  --srt                   额外产出字幕（Understanding 使用句级时间，事后补字幕不重转）
  --align-engine native   多语言字幕对齐（Qwen3-ForcedAligner，需下载）；auto/fa-zh 见 --help
  --num-speakers N        已知说话人数（pyannote 引擎，最准的人数控法）
  --pyannote-chunk-s N    pyannote 分块时长（长素材降内存峰值，默认 900，0 关闭）
  --itn-backend auto      ITN 后端（有 WeTextProcessing 就用，否则自写规则）
  --asr-engine aed        换识别引擎（中/英/粤更准）；换引擎会自动用新缓存重转，不复用旧结果
  --replace "错=>对"       确定性专名纠错（同音异字可配 --asr-extra "--fuzzy"），比热词偏置可靠
  --replace-file [词典.txt]  纠错词典（每行 "错=>对"）；未指定=自动加载根目录 replace_dict.txt；裸写=根目录 replace_dict.txt
  --replace-save [词典.txt]  把本次纠错条目合并写回词典（裸写=根目录 replace_dict.txt），下次 --replace-file 裸写即自动带上
  --denoise               转写前 ZipEnhancer 降噪（仅真实含 BGM/强噪素材）
  --vad firered           改 VAD 后端（默认 fsmn）
  --asr-extra "--min-seg 300"  其余 qwen_asr 参数原样透传
  --clean                 完成后删除中间件（三份 wav 与转写缓存 json），只留成稿
  --flat                  平铺输出：成稿另存素材同目录，保留工作目录与 md 底稿
  --log                   本次运行输出落 <输出目录>/run.log
  --verbose               实时透传子进程输出，排查卡顿与失败原因用

运行期自检：
  跑前查显存，可用量不足给出提示（不阻断）；素材无音轨时直接归类为「无音轨」而不是抛 ffmpeg 原始输出；
  转写后若只得到 1 个说话人且用的是默认 campp，会提示改用 --meeting 或 pyannote 重试；
  批量处理打印 [i/N] 计数与每个素材用时，收尾给总耗时与均值。

完成判定与续跑：
  md 与 docx 齐备才算完成；只有 md 而缺 docx 时只补排版，
  不重跑分离与转写。转写按配置分文件缓存，阈值/热词/识别引擎/识别参数任一不同
  即互不复用；--force 才全部重跑。注意 --clean 会删掉缓存 json 与中间 wav：之后若要换参数
  重转，会重新走一遍分离（这是有意取舍，用 --clean 换磁盘空间）。
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SENTS_PER_PARA = 4  # 转写文稿分段：每几句拼一段
# 管线自身保留的 qwen_asr 参数，禁止经 --asr-extra 二次传入（否则重复传参会破坏调用契约）
RESERVED_ASR_ARGS = {"--job-config", "--diarize", "--audio"}
CLOUD_MODEL_CHOICES = ("filetrans", "understanding", "omni", "auto")
# 经任务配置 JSON 透传给 qwen_asr 的键（其余参数一律走命令行 extra，避免"未知项"报错）
ASR_JOB_KEYS = ("threshold", "diarize_engine", "hotwords", "names", "srt", "vtt", "engine")

_asr_script_cache = None


def child_env(**overrides) -> dict:
    """子进程环境：把 Python 侧标准输出锁死为 UTF-8。
    中文 Windows 默认 cp936，父进程若按 cp936 解码子进程的 UTF-8 字节会抛
    UnicodeDecodeError（reader 线程崩掉、捕获输出静默变 None），故子进程输出编码
    与父进程解码编码两端必须同时锁定，缺一端就丢日志。"""
    env = os.environ | {"PYTHONIOENCODING": "utf-8",
                        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}
    if os.name != "nt":
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.update(overrides)
    return env


def run_child(cmd: list, verbose: bool = False, env: dict = None):
    """统一子进程调用：默认捕获输出并按 UTF-8 解码（errors=replace 兜底不崩）；
    verbose=True 时输出实时透传终端（排查卡顿与失败原因用）"""
    if verbose:
        return subprocess.run(cmd, check=True, env=env, shell=False, stdout=sys.__stderr__)
    return subprocess.run(cmd, check=True, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env, shell=False)


def run_demucs(binary, model, media, tmp, require_gpu):
    """独立进程隔离图捕获和显存。退出异常时由原版在同一 GPU 重试一次。"""
    start = time.perf_counter()
    args = [*(["--device", "cuda:0"] if require_gpu else []), "-n", model,
            "--two-stems=vocals", "-o", str(tmp), str(media)]
    env = child_env(HF_HUB_OFFLINE="1")
    stats = {"demucs_backend": "cli"}
    if require_gpu and model == "htdemucs" and os.environ.get("AV2M_DEMUCS_CUDA", "1") != "0":
        helper = SCRIPT_DIR / "tools" / "demucs_cuda.py"
        try:
            run_child([sys.executable, str(helper), *args], verbose=True, env=env)
            stats = json.loads((tmp / "demucs.json").read_text(encoding="utf-8"))
        except subprocess.CalledProcessError as exc:
            _degraded("Demucs CUDA 加速失败，回退原版 GPU 分离", exc)
    if stats["demucs_backend"] == "cli":
        run_child([binary, *args], verbose=True, env=env)
    stats["demucs_s"] = round(time.perf_counter() - start, 3)
    return stats


def run_output(cmd: list, env: dict = None) -> str:
    """取一次性短输出（如 ffprobe 查询），固定 UTF-8 解码"""
    r = subprocess.run(cmd, check=False, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, shell=False)
    return r.stdout


def _ffmpeg_outputs(source, outputs, filters=()):
    """单次读源生成多个输出，全部产出非空后再逐文件原子发布。"""
    if not outputs:
        return
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(source), *filters]
    staged = []
    try:
        for options, target in outputs:
            # 保留真实扩展名让 FFmpeg 选择封装格式。中断时半成品不能命中存在性缓存。
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".av-media-",
                                             suffix=target.suffix, delete=False) as stream:
                temp = Path(stream.name)
            staged.append((temp, target))
            cmd.extend([*options, str(temp)])
        run_child(cmd, env=child_env())
        for temp, target in staged:
            if not temp.stat().st_size:
                raise RuntimeError(f"FFmpeg 未生成有效的 {target.name}")
        for temp, target in staged:
            temp.replace(target)
    finally:
        for temp, _ in staged:
            temp.unlink(missing_ok=True)


def split_asr_extra(text: str) -> list:
    """分割 --asr-extra 参数串：按空白切分，支持单/双引号包裹含空格的值。
    刻意不用 shlex：其 posix 模式把反斜杠当转义符，Windows 路径
    （如 --replace-file D:\\dict.txt）会被吃掉一个字符。"""
    tokens, buf, quote = [], [], None
    for ch in text:
        if quote:
            if ch == quote:
                quote = None
            else:
                buf.append(ch)
        elif ch == "'" or ch == '"':
            quote = ch
        elif ch.isspace():
            if buf:
                tokens.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def resolve_asr_extra(engine, extra):
    """在判定成稿和识别缓存前显式解析云端模型，确保两层缓存与子进程一致。"""
    extra = list(extra or [])
    flags = [arg.partition("=")[0] for arg in extra if arg.startswith("--cloud-")]
    if any(flag not in ("--cloud-model", "--cloud-url") for flag in flags):
        raise argparse.ArgumentError(None, "不支持的云端参数，仅允许 --cloud-model 和 --cloud-url")
    if len(flags) != len(set(flags)):
        raise argparse.ArgumentError(None, "请勿重复指定云端模型或音频 URL")
    if engine != "cloud":
        if flags:
            raise argparse.ArgumentError(None, "云端参数需要 --asr-engine cloud")
        return extra, None
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--cloud-model", choices=CLOUD_MODEL_CHOICES, default="auto")
    parser.add_argument("--cloud-url")
    options, rest = parser.parse_known_args(extra)
    model = "filetrans" if options.cloud_model == "auto" else options.cloud_model
    if options.cloud_url is not None:
        if model != "filetrans" or not options.cloud_url.startswith(("https://", "http://")):
            raise argparse.ArgumentError(None, "--cloud-url 只接受 Filetrans 的 HTTP(S) 音频链接")
        rest += ["--cloud-url", options.cloud_url]
    return rest + ["--cloud-model", model], model


def _cache_engine(engine, cloud_model):
    # 旧 Filetrans 缓存只有 segments，没有会议原文和 RTTM 依赖的云端分人 lines。
    return "cloud-filetrans-v2" if cloud_model == "filetrans" else engine


class AudioTrackMissing(RuntimeError):
    """素材没有可解析的音轨：视频无音轨，或音频文件损坏/非有效音频"""


class _Tee:
    """把标准输出/错误同时写到终端与日志文件（--log 用）"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:
                pass
        return len(data)

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self):
        return False

    def reconfigure(self, **kwargs):  # 兼容调用方对 stdout 的 reconfigure
        pass


def gpu_memory_mb():
    """返回 (总显存, 已用显存) 单位 MB；无 nvidia-smi 或读不到时返回 None"""
    try:
        out = run_output(["nvidia-smi", "--query-gpu=memory.total,memory.used",
                          "--format=csv,noheader,nounits"])
    except (FileNotFoundError, OSError):
        return None
    first = out.strip().splitlines()[0].strip() if out.strip() else ""
    parts = [p.strip() for p in first.split(",")]
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def warn_low_vram(need_mb: int = 4600) -> None:
    """跑前显存预检（只提示不阻断）。实测参考：本链路峰值增量约 4.4 GB，
    阈值取 4600 MB 覆盖峰值（4.0~4.4 GB 区间不再漏报）；Demucs 与转写串行，
    各占一段峰值；卡上若已有常驻服务容易挤到上限。"""
    mem = gpu_memory_mb()
    if mem is None:
        return
    total, used = mem
    free = total - used
    if free < need_mb:
        print(f"[提示] 显存可用约 {free} MB（已用 {used} / 共 {total} MB），低于建议的 {need_mb} MB。"
              f"可先停掉其它占卡程序，或用 --no-separate 省下 Demucs 那一份", file=sys.stderr)


def prune_cache_dir(out_dir: Path, max_age_days: float = None,
                    max_size: str = None) -> int:
    """按年龄/容量清理输出目录里的中间件。返回进程退出码（0 成功，1 参数错）。

    实现放在 tools/prune_cache.py，这里只做 CLI 到库的桥接：淘汰规则（哪些文件
    可删、年龄与容量怎么取并集）有独立单测，写在管线里就会让 2300 行的主文件
    继续膨胀。

    淘汰永远不碰成稿：可删清单是文件名白名单（人声/转写缓存），
    会议原文/转写文稿/会议纪要一类成稿不在其中。
    """
    tool = SCRIPT_DIR / "tools" / "prune_cache.py"
    if not tool.is_file():
        print("[提示] 找不到 tools/prune_cache.py，跳过缓存清理", file=sys.stderr)
        return 0
    cmd = [sys.executable, str(tool), str(out_dir)]
    if max_age_days is not None:
        cmd += ["--max-age", str(max_age_days)]
    if max_size:
        cmd += ["--max-size", str(max_size)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", check=False, env=child_env(), shell=False)
        for line in ((proc.stdout or "") + (proc.stderr or "")).strip().splitlines():
            if line.strip():
                print(line.strip())
        return 0 if proc.returncode == 0 else 1
    except OSError as exc:
        print(f"[提示] 缓存清理未执行（{type(exc).__name__}），继续转写", file=sys.stderr)
        return 0


def clean_intermediates(stem_dir: Path) -> list:
    """--clean：删掉分离与转写的中间件，只留成稿（转写文稿/会议原文的 md、docx、srt）。
    拆轨产物（无声视频/完整音轨）与用户素材不动——它们是可以复用的分流件。"""
    names = ["人声.wav", "背景音.wav", "人声_转写用.wav",
             "人声_转写用.json", "人声_转写用.srt", "_asr_job.json"]
    names += [p.name for p in stem_dir.glob("转写结果*.json")]
    removed = []
    for name in sorted(set(names)):
        p = stem_dir / name
        if p.is_file():
            try:
                p.unlink()
                removed.append(name)
            except OSError:
                pass
    return removed


def flatten_outputs(stem_dir: Path, media: Path, out_stem: str,
                    extensions=(".docx", ".srt", ".vtt", ".rttm")) -> None:
    """仅发布本次请求的成稿。保留工作目录中的 md、缓存和用户文件。"""
    for ext in extensions:
        src = stem_dir / f"{out_stem}{ext}"
        if src.is_file():
            state.publish_flat(src, media.parent / src.name)


_DEGRADED_SEEN = set()


def _degraded(what: str, exc: Exception) -> None:
    """记录一次「能力降级」：功能还能继续，但某条路径没走成。

    为什么统一成一个口子：探测类函数（音量、信噪比、pyannote 可用性）失败时返回
    None/False 是对的——它们本就是可选增强，失败不该中断转写。但此前异常类型被
    完全吞掉，出问题时用户只看到「没有这个能力」，看不出是缺包、文件坏了还是参数
    不对（2026-12-05 CI 那个 docx 用例崩整个文件，就是同一类静默模式的变体）。

    同一 (能力, 异常类型) 只报一次：批量跑几十个素材时逐条打印会淹没真正的告警。
    """
    key = (what, type(exc).__name__)
    if key in _DEGRADED_SEEN:
        return
    _DEGRADED_SEEN.add(key)
    print(f"[降级] {what}：{type(exc).__name__}: {exc}", file=sys.stderr)


def _audio_stats(path: Path):
    """分块统计单声道峰值、整体 RMS 和 20ms 帧电平，只保留每帧一个数。"""
    import numpy as np
    import soundfile as sf
    with sf.SoundFile(str(path)) as audio:
        win = max(1, int(audio.samplerate * 0.02))
        peak = total = count = 0
        levels = []
        for data in audio.blocks(blocksize=win * 1024, dtype="float32", always_2d=True):
            if data.shape[1] == 2:
                mono = (data[:, 0] + data[:, 1]) * np.float32(0.5)
            elif data.shape[1] == 1:
                mono = data[:, 0]
            else:
                mono = data.mean(axis=1)
            if not mono.size:
                continue
            peak = max(peak, float(np.max(np.abs(mono))))
            sq = mono ** 2
            count += mono.size
            total += float(sq.sum(dtype=np.float64))
            frames = sq[:mono.size // win * win].reshape(-1, win)
            levels.append(np.sqrt(frames.mean(axis=1)))
    if not count:
        return None
    rms = np.concatenate(levels)
    rms = rms[rms > 0]
    def db(x):
        return 20 * math.log10(max(x, 1e-9))
    noise, speech = (map(db, np.percentile(rms, [10, 90])) if rms.size >= 5 else (None, None))
    return db(peak), db(math.sqrt(total / count)), noise, speech


def wav_rms_db(path: Path):
    try:
        stats = _audio_stats(path)
        return stats[1] if stats else None
    except Exception as exc:
        _degraded("整体音量探测", exc)
        return None


def estimate_snr_db(path: Path):
    try:
        stats = _audio_stats(path)
        if stats and stats[2] is not None:
            return stats[3] - stats[2]
    except Exception as exc:
        _degraded("信噪比估算", exc)
    return None


def measure_loudness(path: Path, *, levels=None):
    try:
        stats = _audio_stats(path)
        if stats and stats[3] is not None:
            if levels is not None:
                levels["snr"] = stats[3] - stats[2]
            return stats[0], stats[3]
    except Exception as exc:
        _degraded("峰值与语音电平探测", exc)
    return None


def maybe_normalize_loudness(vocals_asr: Path, stem: str, *, levels=None) -> bool:
    """检测到整体偏小时做 EBU R128 响度归一化，原地替换。

    为什么条件启用而不是默认全开：归一化会改变波形，对已经正常的素材
    可能引入削波或过度压缩，反而拉低识别率。只在"明显偏小"时动手。
    判据取两条同时成立：峰值 < -6 dBFS 且语音段 RMS < -30 dBFS。
    实测安静会议（TTS 素材衰减 20dB）峰值约 -26 dBFS、语音 RMS 约 -38 dBFS，
    正常录音两者分别在 -1 与 -20 dBFS 附近，间隔足够宽。

    返回 True 表示做了归一化（调用方据此把该状态写进缓存键）。
    """
    m = measure_loudness(vocals_asr, levels=levels)
    if m is None:
        return False
    peak_db, rms_db = m
    if peak_db >= -6.0 or rms_db >= -30.0:
        return False
    tmp = vocals_asr.with_suffix(".norm.wav")
    print(f"[响度] {stem}：峰值 {peak_db:.0f} dBFS / 语音 RMS {rms_db:.0f} dBFS 偏小，"
          f"做 EBU R128 归一化（I=-16 TP=-1.5 LRA=11）")
    try:
        run_child(["ffmpeg", "-y", "-v", "error", "-i", str(vocals_asr), "-af",
                   "loudnorm=I=-16:TP=-1.5:LRA=11", str(tmp)], env=child_env())
    except subprocess.CalledProcessError as e:
        print(f"[warn] 响度归一化失败，沿用原音频: {e}", file=sys.stderr)
        tmp.unlink(missing_ok=True)
        return False
    if not tmp.is_file() or tmp.stat().st_size == 0:
        print("[warn] 响度归一化未产出文件，沿用原音频", file=sys.stderr)
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(vocals_asr)
    return True


def decode_16k_mono_tmp(media: Path):
    """ffmpeg 把任意容器解码为 16k mono wav 临时文件（供分离前 SNR 探测，视频/音频通用）。
    失败返回 None，不阻断主流程。"""
    out = Path(tempfile.gettempdir()) / f"snr_probe_{media.stem[:40]}_{os.getpid()}.wav"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(media), "-ac", "1",
                        "-ar", "16000", str(out)], capture_output=True)
    if r.returncode != 0 or not out.is_file():
        out.unlink(missing_ok=True)
        return None
    return out


def asr_script() -> Path:
    """定位转写引擎 qwen_asr.py（惰性查找：仅在真正转写时调用，不影响 --help）：
    环境变量 VOICE_ASR_SCRIPT → 同目录 → 技能目录（本仓库布局）"""
    global _asr_script_cache
    if _asr_script_cache is not None:
        return _asr_script_cache
    env = os.environ.get("VOICE_ASR_SCRIPT")
    cands = ([Path(env)] if env else []) + [
        SCRIPT_DIR / "qwen_asr.py",
        SCRIPT_DIR / "skills" / "funasr-transcribe" / "scripts" / "qwen_asr.py"]
    for c in cands:
        if c.is_file():
            _asr_script_cache = c
            return c
    sys.exit("找不到 qwen_asr.py：请用环境变量 VOICE_ASR_SCRIPT 指定其路径")


VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts",
              ".wmv", ".m4v", ".3gp", ".mpg", ".mpeg"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma", ".amr"}
MEDIA_EXTS = VIDEO_EXTS | AUDIO_EXTS

# 退出码分区：给程序消费（--json、MCP、CI）用稳定契约，一旦发布不得改名或改值。
# 0 成功 / 1 有素材失败 / 2 参数错误 / 20 输入不存在 / 30 参数互斥冲突。
# 参考 gh CLI 的做法：只定义少数几档并明确「单个命令可能另有细分」，不做穷举。
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_INPUT_MISSING = 20
EXIT_CONFLICT = 30

# 错误码 → 建议动作。--json 模式下随错误一起返回，让 agent 知道下一步该改什么。
ERROR_HINTS = {
    EXIT_USAGE: "检查参数拼写与取值；加 --help 看完整参数表",
    EXIT_INPUT_MISSING: "确认路径存在；目录模式下确认里面有受支持的音视频文件",
    EXIT_CONFLICT: "去掉互斥参数中的一个；--meeting 与 --no-diarize 不能同时使用",
    EXIT_FAILED: "看 items 里各素材的 error 与 artifacts；单素材失败不影响其余素材",
}
# 源音轨编码 → 无损 copy 时的容器扩展名（codec 名不带点；aac 之外的冷门编码落 mka 万能容器）
AUDIO_EXT = {"aac": ".m4a", "mp3": ".mp3", "flac": ".flac",
             "opus": ".opus", "vorbis": ".ogg", "ac3": ".ac3", "eac3": ".eac3"}

# FireRedVAD 权重目录（与 qwen_asr.py 的 FIRERED_VAD_DIR 同源）
FIRERED_VAD_DIR = Path.home() / ".cache" / "fireredvad" / "FireRedVAD" / "VAD"


def resolve_vad_arg(vad, diarize: bool) -> str:
    """把 --vad auto 解析成具体后端名，供子进程与缓存键共用同一份口径。

    与 qwen_asr.resolve_vad_backend 同源：分离链路用 fsmn（段边界即声纹聚类单元，
    实测碎段会拉高 DER），纯分段链路（--no-diarize）用 FireRedVAD（只当识别批边界，
    边界越准越快，实测 8.5s → 0.37s）。这里只查权重文件是否存在，不 import
    fireredvad——主脚本不加载识别栈的重依赖，缺包时由子进程报错。
    """
    if vad and vad != "auto":
        return vad
    if not (FIRERED_VAD_DIR / "model.pth.tar").is_file():
        return "fsmn"
    return "fsmn" if diarize else "firered"



def pyannote_available() -> bool:
    """pyannote.audio 是否可用。只探包导入，不碰模型权重（权重缺失会由 run_pyannote 自己报错）。"""
    try:
        # 探测本身也会触发 pyannote 的遥测初始化，故先关掉再导入。
        # 遥测出厂默认开启并上报 otel.pyannote.ai，与本项目「完全离线」承诺冲突。
        os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
        import pyannote.audio  # noqa: F401  只在探测，真正加载在 qwen_asr 侧
    except Exception as exc:
        _degraded("pyannote 可用性探测", exc)
        return False
    return True


def find_tool(name: str):
    """定位外部命令：优先当前解释器同目录（venv 的 Scripts/bin），再回落 PATH。

    用 venv 里的 python 跑管线时，venv 的 Scripts 通常不在 PATH 里，
    shutil.which("demucs") 会返回 None，即使 demucs 就装在同一 venv 中。
    """
    exe_dir = Path(sys.executable).parent
    for cand in (exe_dir / f"{name}.exe", exe_dir / name):
        if cand.is_file():
            return str(cand)
    return shutil.which(name)


def probe_audio_codec(video: Path) -> str:
    return run_output(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(video)]).strip().lower()


def asr_cache_name(threshold=None, diarize_engine=None, hotwords=None, names=None,
                   srt=False, engine=None, extra=None, tag=None, single=False,
                   dict_hash=None, loudnorm=False) -> str:
    """转写缓存文件名：任一影响识别文本的配置不同 → 缓存不同。

    识别引擎（qwen/aed）输出的文本不同，是缓存键的必需维度——漏掉它会让人以为换了引擎、
    实际拿到的是旧引擎结果；热词、额外 ASR 参数同理不可与默认结果混用。
    tag 用于同一目录内存在多份待转写音频的场景（声道分轨），缺了它两路会命中同一份缓存、
    转出完全相同的文本（实测踩过）。
    dict_hash = 纠错词典内容哈希：词典更新后旧缓存不再复用（否则新词条对已缓存素材不生效）。
    loudnorm = 本次是否对音频做了响度归一化。归一化改波形，识别文本可能不同，
    必须与未归一化的结果分开缓存，否则同一素材换台机器（触发条件不同）会串用。

    srt 刻意不进缓存键：字幕只影响 sentences 字段，lines 的文本完全相同。把 srt 计入键
    会让"先转写、后补字幕"变成整套重转，白烧最贵的识别环节。需要字幕而缓存里没有时，
    走 --align-only 只补对齐（见 call_asr）。参数 srt 保留仅为向后兼容调用签名。

    names 同样刻意不进键（2026-11-18 改）：它只改 lines 的显示名，不参与识别。
    计入键会让"换个称呼"触发整套重转，实测一次 23 分钟素材要重跑 148 秒。
    命中缓存后由 apply_name_overrides 按当前 names 覆盖 spk_name，
    参数保留仅为向后兼容调用签名——勿把 names 重新计入键。"""
    parts = []
    if tag:
        parts.append(str(tag))
    if single:
        parts.append("不分人")
    if engine and engine != "qwen":
        parts.append(engine)
    if diarize_engine == "pyannote":
        parts.append("pyannote")
    if threshold is not None:
        parts.append(f"阈值{threshold}")
    if loudnorm:
        parts.append("响度归一")
    if hotwords:
        parts.append("热词" + hashlib.sha256(hotwords.encode("utf-8")).hexdigest()[:16])
    if dict_hash:
        parts.append("词典" + dict_hash)
    if extra:
        parts.append("扩展" + state.digest(state.review_key(extra))[:16])
    return "转写结果" + ("_" + "_".join(parts) if parts else "") + ".json"


def audio_fingerprint(path: Path) -> str:
    """源音频内容指纹：文件大小 + 首尾各 1MB 的 sha256 前 16 位。

    只取首尾是性能取舍：一小时 44.1kHz 立体声 wav 约 600MB，整文件哈希要 1~2 秒；
    首尾块足以识别「同一目录下人声.wav 被重新分离或替换」，而缓存误复用的代价
    （拿旧文本当新素材结果）远高于这点碰撞概率。
    """
    try:
        size = path.stat().st_size
        h = hashlib.sha256(str(size).encode())
        with path.open("rb") as f:
            h.update(f.read(1024 * 1024))
            if size > 2 * 1024 * 1024:
                f.seek(-1024 * 1024, os.SEEK_END)
                h.update(f.read(1024 * 1024))
        return h.hexdigest()[:16]
    except OSError:
        return ""


def write_cached_subtitles(subs, opts: dict, out_dir: Path, stem: str) -> list:
    """用缓存里已有的 sentences 直接写字幕文件，不重跑对齐。

    场景：先前只出 srt，这次加 --vtt。缓存 sentences 是完整对齐结果，
    格式转换纯属文本重排，没必要再跑一遍对齐模型（那是几秒到几十秒的 GPU 时间）。

    格式与 qwen_asr 的 write_srt/write_vtt 保持一致：SRT 毫秒用逗号、VTT 用点号，
    VTT 首行 WEBVTT。此处独立实现而非 import，是因为主脚本不应为写字幕去
    加载 qwen_asr（它 import 时会拉起 funasr 等重依赖）。
    """
    def fmt(ms, sep):
        ms = max(0, int(ms))
        h, r = divmod(ms, 3600000)
        m, r = divmod(r, 60000)
        s, ms3 = divmod(r, 1000)
        return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms3:03d}"

    cues = []
    for s in subs or []:
        label = ""
        if s.get("spk_name") or s.get("spk") is not None:
            label = f"[{s.get('spk_name') or ('说话人' + str(s['spk']))}] "
        cues.append((f"{label}{s.get('text', '')}", s.get("start_ms", 0), s.get("end_ms", 0)))

    written = []
    if opts.get("srt"):
        p = out_dir / f"{stem}.srt"
        blocks = [f"{i}\n{fmt(a, ',')} --> {fmt(b, ',')}\n{t}\n"
                  for i, (t, a, b) in enumerate(cues, 1)]
        p.write_text("\n".join(blocks), encoding="utf-8")
        written.append(p.name)
    if opts.get("vtt"):
        p = out_dir / f"{stem}.vtt"
        lines = ["WEBVTT", ""]
        for i, (t, a, b) in enumerate(cues, 1):
            lines += [str(i), f"{fmt(a, '.')} --> {fmt(b, '.')}", t, ""]
        p.write_text("\n".join(lines), encoding="utf-8")
        written.append(p.name)
    return written


def _align_srt_only(vocals: Path, cache_json: Path, opts: dict):
    """缓存已有转写、但没有字幕时，只补一遍对齐（--align-only），不重跑识别。

    补字幕的本质只是时间对齐，识别文本完全复用缓存。把这条路径单独开出来，
    才能让 srt 安全地移出缓存键：不然"先前跑过没字幕、现在要字幕"就得整套重转。
    补出的 sentences 写回缓存，下次直接命中，不会每次重算。
    """
    cmd = [sys.executable, str(asr_script()), str(vocals),
           "--align-only", str(cache_json)]
    # 补对齐同样要按用户选的字幕格式产出：qwen_asr 的 --align-only 分支按 --srt/--vtt 落盘
    if opts.get("srt"):
        cmd.append("--srt")
    if opts.get("vtt"):
        cmd.append("--vtt")
    align_engine = opts.get("align_engine")
    if align_engine:
        cmd += ["--align-engine", align_engine]
    if opts.get("language"):
        cmd += ["--language", str(opts["language"])]
    for key in ("max_line", "min_dur", "max_cps"):
        if opts.get(key) is not None:
            cmd += ["--" + key.replace("_", "-"), str(opts[key])]
    result_path = vocals.with_suffix(".json")
    result_path.unlink(missing_ok=True)
    print(f"[补字幕] {vocals.name}：复用缓存转写，按需对齐", file=sys.stderr)
    try:
        run_child(cmd, verbose=bool(opts.get("verbose")), env=child_env())
    except subprocess.CalledProcessError:
        # 对齐失败不该让整份素材判失败：转写成果是有效的，只是没字幕
        print(f"[补字幕] {vocals.name}：对齐失败，本次产出无字幕（转写结果不受影响）",
              file=sys.stderr)
        return _read_json(cache_json)
    payload = _read_json(result_path)
    result_path.unlink(missing_ok=True)
    if not _schema_ok(payload) or not payload.get("sentences"):
        raise RuntimeError("对齐子进程未返回有效字幕，原转写缓存已保留")
    return payload


# AsrWorker 的实现移到 tools/asr_worker.py：那段逻辑（拉起子进程 / 按行收发 JSON /
# 超时与回退）与识别引擎无关，任何「一次加载、多次调用」的子进程协议都适用。
# 环境构造与降级日志由这里注入，模块本身不反向依赖主管线。
sys.path.insert(0, str(SCRIPT_DIR / "tools"))
import run_state as state  # noqa: E402
from asr_worker import AsrWorker, WorkerPool  # noqa: E402

_worker_pool = WorkerPool()


def _new_worker(script: Path, verbose: bool = False, timeout_s: float = None) -> AsrWorker:
    """构造 worker 并注入主管线特有的环境构造与降级日志。"""
    return AsrWorker(script, env_factory=child_env, on_degraded=_degraded,
                     verbose=verbose, timeout_s=timeout_s)


def asr_worker(script: Path, verbose: bool = False):
    """进程内单例：整批素材共用一个常驻转写进程"""
    return _worker_pool.get(script, env_factory=child_env, on_degraded=_degraded,
                            verbose=verbose)


def shutdown_asr_worker():
    _worker_pool.shutdown()


def start_pipeline(opts):
    """仅为 GPU 本地会议提前启动识别进程，不改变模型参数或转写缓存键。"""
    if (not opts.get("require_gpu") or opts.get("engine") not in (None, "qwen")
            or opts.get("diarize_engine") != "pyannote" or opts.get("no_diarize")
            or os.getenv("AV2M_PIPELINE", "1") == "0"):
        return False
    worker = asr_worker(asr_script(), verbose=bool(opts.get("verbose")))
    return worker.preload()


def call_asr(vocals: Path, opts: dict, force: bool = False, tag: str = None):
    """调 qwen_asr.py 转写（默认 --diarize：说话人分离；opts.no_diarize=True 跳过），返回结构化 JSON。
    opts 键：threshold / diarize_engine / hotwords / names / srt / engine（识别引擎）/ no_diarize
             extra（额外 ASR 参数列表，命令行追加）/ verbose（子进程输出实时透传）
    缓存已存在且非 --force 时直接复用（转写是最贵环节，支持断点续跑）；
    白名单键走任务配置 JSON，其余额外参数以命令行形式追加。

    命中缓存时校验 _source_fp：同一目录的人声.wav 被重新分离或手工替换后，缓存键
    （只含配置维度）不会变，不校验就会把旧文本当新素材结果。旧缓存没有该字段时
    视为兼容并补写当前指纹，不强制重转（避免升级即全量重跑）。

    缓存读失败（写缓存时被杀、磁盘满留下半截 json）按未命中处理并重转，不让一份
    坏缓存把这份素材永久卡死；写缓存一律先写 .tmp 再 os.replace，避免留下半截文件。"""
    extra, cloud_model = resolve_asr_extra(opts.get("engine"), opts.get("extra"))
    # 纯字幕参数不进缓存键：它们只影响 sentences/.srt，不影响 lines 的文本。
    # 计入键会让"换对齐后端"或"调字幕字数"变成整套重转；正确做法是命中缓存后补对齐通道。
    SUBTITLE_ONLY_ARGS = {"--align-engine", "--max-line", "--min-dur", "--max-cps"}
    # 与升级前默认等价的取值也不进键：旧缓存是按 fsmn 跑的、键里没有 --vad，
    # 新版恒显式下发解析结果，把 fsmn 计进键等于让所有历史缓存失效、白烧一次全量重转。
    KEY_EQUIV = {("--vad", "fsmn")}
    key_extra = []
    i = 0
    while i < len(extra):
        tok = extra[i]
        nxt = extra[i + 1] if i + 1 < len(extra) else None
        if tok in SUBTITLE_ONLY_ARGS or (tok, nxt) in KEY_EQUIV:
            i += 2
            continue
        key_extra.append(tok)
        if nxt is not None and not nxt.startswith("--"):
            key_extra.append(nxt)
            i += 2
        else:
            i += 1
    cache_json = vocals.parent / asr_cache_name(
        opts.get("threshold"), opts.get("diarize_engine"), opts.get("hotwords"),
        opts.get("names"), bool(opts.get("srt")), _cache_engine(opts.get("engine"), cloud_model),
        key_extra, tag,
        single=bool(opts.get("no_diarize")), dict_hash=opts.get("dict_hash"),
        loudnorm=bool(opts.get("loudnorm")))
    source_fp = audio_fingerprint(vocals)

    def _need_srt(payload):
        """本素材要字幕、而缓存里没有 sentences 时，补一次对齐（不重转）。

        缓存已有 sentences 时不补对齐，但若用户这次要的格式（srt/vtt）还没落盘，
        仍需按缓存里的 sentences 直接写——否则"先前只出 srt，这次加 --vtt"会拿不到文件。
        两条分支都先按本次 names 覆盖显示名：缓存里的 spk_name 是上次跑时的值，直接
        拿去出稿会让「改了名字但命中缓存」的素材显示旧名字（改名不进缓存键的必然结果）。
        """
        if opts.get("runtime") is not None:
            opts["runtime"].setdefault("asr", "cache")
        if not (opts.get("srt") or opts.get("vtt")):
            return apply_name_overrides(payload, opts.get("names"))
        if payload.get("_alignment") != state.alignment_key(opts):
            payload.pop("sentences", None)
            _write_json(cache_json, payload)
        subs = payload.get("sentences")
        if not subs:
            payload = _align_srt_only(vocals, cache_json, opts)
            if not payload or not payload.get("sentences"):
                return payload
            payload["_alignment"] = state.alignment_key(opts)
            _write_json(cache_json, payload)
            subs = payload["sentences"]
        apply_name_overrides(payload, opts.get("names"))
        written = write_cached_subtitles(subs, opts, vocals.parent, vocals.stem)
        if written:
            print(f"[补字幕] {vocals.name}：按缓存 sentences 补写 {', '.join(written)}",
                  file=sys.stderr)
        return payload

    if cache_json.exists() and not force:
        payload = _read_json(cache_json)
        if not isinstance(payload, dict):
            payload = None
        if payload is not None and not _schema_ok(payload):
            # 结构版本不认识：字段含义可能已变，复用它等于拿错数据当结果
            print(f"[缓存] {cache_json.name} 结构版本 {payload.get('schema_version')} "
                  f"当前仅支持 {CACHE_SCHEMA_VERSION}，按未命中重转", file=sys.stderr)
            payload = None
        if payload is not None:
            cached_fp = payload.get("_source_fp")
            if not cached_fp:
                payload["_source_fp"] = source_fp
                _write_json(cache_json, payload)
                return _need_srt(payload)
            if cached_fp == source_fp:
                return _need_srt(payload)
            print(f"[缓存] {vocals.name} 源音频已变化（指纹 {cached_fp}→{source_fp}），重转",
                  file=sys.stderr)
        else:
            print(f"[缓存] {cache_json.name} 无法解析，按未命中重转", file=sys.stderr)
    if opts.get("runtime") is not None:
        opts["runtime"]["asr"] = "inference"
    raw_json = vocals.parent / (vocals.stem + ".json")  # qwen_asr 固定输出名：<音频名>.json
    raw_srt = vocals.with_suffix(".srt")
    cfg_path = vocals.parent / "_asr_job.json"
    # 只透传 qwen_asr 认识的键：opts 里的 extra / verbose 不是它的参数，混进去会被判"未知项"退出
    cfg = {k: opts[k] for k in ASR_JOB_KEYS if opts.get(k) not in (None, False)}
    cfg.pop("names", None)  # 显示名只在出稿层覆盖，清空姓名时可恢复声纹身份
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    raw_json.unlink(missing_ok=True)
    raw_srt.unlink(missing_ok=True)
    vocals.with_suffix(".vtt").unlink(missing_ok=True)
    cmd = [sys.executable, str(asr_script()), str(vocals)]
    if not opts.get("no_diarize"):
        cmd.append("--diarize")
    cmd += ["--job-config", str(cfg_path)] + extra
    # 优先走常驻 worker：批量场景下模型只加载一次；worker 不可用时回退逐文件子进程，
    # 最坏情形与改造前等价。verbose 模式必须走逐文件（要实时看子进程输出）。
    # cmd[3:] 是音频路径之后的参数；音频单独传，避免 worker 侧重复拼一个位置参数。
    res = None
    try:
        # Filetrans 的异步任务有独立轮询期限。不能因 worker 超时丢失 OSS 清理机会或重复提交。
        if cloud_model != "filetrans" and (opts.get("_pipeline") or not opts.get("verbose")):
            res = asr_worker(asr_script()).run(vocals, cmd[3:])
        if res is None:
            env = child_env()
            if "--cloud-url" in cmd:
                # 仅通过本次子进程的环境传递，避免签名出现在命令行和异常中。
                index = cmd.index("--cloud-url")
                env["AV2M_CLOUD_URL"] = cmd[index + 1]
                cmd[index:index + 2] = ["--cloud-url-env"]
            child = run_child(cmd, verbose=bool(opts.get("verbose")), env=env)
            if cloud_model == "filetrans" and getattr(child, "stderr", None):
                for line in child.stderr.splitlines():
                    if "OSS" in line:
                        print(re.sub(r"https?://\S+", "[链接已隐藏]", line), file=sys.stderr)
        elif not res[0]:
            raise RuntimeError(f"转写失败：{res[1]}")
    finally:
        cfg_path.unlink(missing_ok=True)
    # 补写源指纹：下次命中时据此判断素材是否被换过
    payload = _read_json(raw_json)
    if not _schema_ok(payload) or not any(k in payload for k in ("lines", "text", "segments")):
        raise RuntimeError("识别未生成有效 JSON，保留原缓存")
    if payload.get("sentences"):
        payload["_alignment"] = state.alignment_key(opts)
    payload["_source_fp"] = source_fp
    _write_json(cache_json, payload)
    raw_json.unlink(missing_ok=True)
    # 写缓存后统一再过一遍覆盖：子进程按 --names 写好了 spk_name，但分轨与云端
    # 通道各有自己的赋值路径，这里以 spk 下标为准收口，避免不同通道行为不一致。
    payload = apply_name_overrides(payload, opts.get("names"))
    if payload.get("sentences") and opts.get("names"):
        write_cached_subtitles(payload["sentences"], opts, vocals.parent, vocals.stem)
    return payload


def emit_error(json_out: bool, code: int, message: str) -> None:
    """统一错误输出：--json 模式打结构化错误对象到 stdout，否则维持原有中文提示。
    错误体含 code 与 suggestion，agent 不必解析人话就能决定下一步。"""
    hint = ERROR_HINTS.get(code, "")
    if json_out:
        # 这些错误点都发生在 stdout 改道之前，所以直接写当前 stdout 即可
        print(json.dumps({"error": True, "code": code, "message": message,
                          "suggestion": hint}, ensure_ascii=False), flush=True)
    else:
        print(message, file=sys.stderr)


def manifest_item(media: Path, out_dir: Path, status: str, detail, seconds: float,
                  topic: str = None) -> dict:
    """一条素材的处理记录。产物按实际存在列出，不按预期列出——
    清单的价值在于「这份成稿确实在磁盘上」，写预期产物就等于失去核对能力。
    `--flat` 模式下成稿落在素材同目录，故两处都查。
    topic 与出稿同名规则共用 output_stem()：清单列的名字必须和实际产物一致，
    否则带主题出稿时清单里只剩一条都不存在的旧名。"""
    stem_dir = out_dir / media.stem
    names = (output_stem(media, True, topic), output_stem(media, False, topic))
    artifacts = []
    for base in names:
        for ext in (".md", ".docx", ".srt", ".vtt", ".rttm"):
            for cand in (stem_dir / f"{base}{ext}", media.parent / f"{base}{ext}"):
                if cand.is_file():
                    artifacts.append(str(cand))
                    break
    for extra in ("speaker_db.json",):
        p = stem_dir / extra
        if p.is_file():
            artifacts.append(str(p))
    item = {"source": str(media), "status": status, "seconds": seconds,
            "artifacts": artifacts}
    if detail:
        item["error"] = str(detail)
    try:
        item["source_bytes"] = media.stat().st_size
    except OSError:
        pass
    return item


def _read_json(path: Path):
    """读 JSON；解析失败或读不到返回 None（损坏缓存按未命中处理）"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# 转写结果结构版本：与 qwen_asr.SCHEMA_VERSION 同步，lines 结构改动时两边一起升
CACHE_SCHEMA_VERSION = 1


def _schema_ok(payload) -> bool:
    """缓存是否可安全复用的结构校验。

    只看能不能识别版本，不逐字段深检——字段级缺失由调用方 .get 兜底散步即可，
    真正会把错数据当结果用的是结构变体（比如 lines 改成嵌套字典）。
    版本号缺失时按 v1 认：升级前的老缓存正是这套字段，不自作主张重转白烧识别。
    """
    if not isinstance(payload, dict):
        return False
    return payload.get("schema_version", 1) == CACHE_SCHEMA_VERSION



def _write_json(path: Path, payload) -> None:
    state.write_json(path, payload)


def transcript_md(payload: dict, stem: str) -> str:
    """默认模式：转写文稿——从说话人分段结构拼全文，按 4 句一段成稿（不带说话人标签）"""
    lines = payload.get("lines") or []
    text = "\n".join((l.get("text") or "").strip() for l in lines).strip()
    if not text:
        text = (payload.get("text") or "").strip()  # 兜底非 diarize 结构
    if not text:
        return ""
    sents = [s.strip() for s in re.split(r"(?<=[。！？!?])", text.replace("\n", "")) if s.strip()]
    paras = ["".join(sents[i:i + SENTS_PER_PARA]) for i in range(0, len(sents), SENTS_PER_PARA)]
    return f"# 转写文稿：{stem}\n\n" + "\n\n".join(paras) + "\n"


def write_rttm(lines, path: Path, uri: str) -> int:
    """写 RTTM 说话人日志，返回写入行数。

    格式（dscore / pyannote.metrics / meeteval 都直接读）：
      SPEAKER <文件标识> 1 <起点秒> <时长秒> <NA> <NA> <说话人> <NA> <NA>
    由主管线自己写而不是转存子进程的产物：缓存命中时子进程根本没跑，而 lines 一定
    在 payload 里，一份数据源才能让"首次运行"和"补文件"两条路径都成立。
    """
    rows = []
    for l in lines or []:
        # 可读稿可换人，但日志必须能还原本次改名后的原始分离轨。
        if l.get("review_added"):
            continue
        spk = l.get("unreviewed_spk", l.get("spk"))
        if spk is None:
            continue
        start = max(0.0, int(l.get("start_ms", 0)) / 1000.0)
        end = max(start, int(l.get("end_ms", 0)) / 1000.0)
        if end - start <= 0:
            continue
        name = l.get("unreviewed_spk_name") if "unreviewed_spk" in l else l.get("spk_name")
        label = re.sub(r"\s+", "_", str(name or f"spk{spk}"))
        rows.append(f"SPEAKER {uri} 1 {start:.3f} {end - start:.3f} <NA> <NA> {label} <NA> <NA>")
    path.write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    return len(rows)


# 成稿命名规则（2026-12-07 用户裁决）：给了主题就出「原文-<主题>-<日期>」/「纪要-<主题>-<日期>」，
# 否则沿用旧名「会议原文-<录音名>」。日期取录音文件名里的 8 位录制日，取不到时用文件 mtime。
# 只在这一处生成名字，三处调用点（出稿判定、转写主流程、manifest）都走它，
# 分头拼字符串必然漂移——改一次名字要改四个地方，实测漏过两处。
_TOPIC_DATE_RE = re.compile(r"(20\d{6})")


def topic_date_stem(media: Path) -> str:
    """录音文件名里的 8 位日期；取不到时回落文件修改日期。"""
    m = _TOPIC_DATE_RE.search(media.stem)
    if m:
        return m.group(1)
    try:
        return time.strftime("%Y%m%d", time.localtime(media.stat().st_mtime))
    except OSError:
        return time.strftime("%Y%m%d")


def output_stem(media: Path, meeting: bool, topic: str = None) -> str:
    """成稿文件名主干（不含扩展名）。

    topic 给定时产出「原文-<主题>-<日期>」/「纪要-<主题>-<日期>」；未给定时保持历史命名，
    避免既有调用方与缓存目录结构被打断。主题里的路径分隔符与首尾空白要清掉——
    它直接拼进文件名，一个斜杠就会让产物落到别处。
    """
    if topic:
        clean = re.sub(r'[\\/:*?"<>|]', "_", topic).strip()
        if clean:
            kind = "原文" if meeting else "转写"
            return f"{kind}-{clean}-{topic_date_stem(media)}"
    return f"会议原文-{media.stem}" if meeting else f"转写文稿-{media.stem}"


def _fmt_dur(ms) -> str:
    """毫秒 -> 人读时长（1小时03分05秒 / 3分05秒）"""
    s = max(0, int(ms)) // 1000
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h}小时{m:02d}分{s:02d}秒" if h else f"{m}分{s:02d}秒"


def _fmt_ts(ms) -> str:
    """毫秒 -> 时间戳，超 1 小时自动带小时位（1:52:09），否则 mm:ss。

    旧实现是 `divmod(秒, 60)` 只取分钟，2 小时素材印成 `[112:09]`——数值没错，
    但读者换算不出是第几小时。改成带小时位后，下游解析器要能认两种形态，
    见 tools/speaker_timeline.py 与纪要校验器的 `_TS_RE`。
    """
    s = max(0, int(ms)) // 1000
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ---- 成稿可读性：清洗与合并（纯函数，无 IO，可单测） ----
# 背景：原始转写是「一句一块」，1 小时 52 分的双人通话实测 1017 个有效块里有 25% 是
# ≤4 字的碎块（「嗯。」「那么。」「对。」），5% 是把语气词误听成日/韩/泰文的幻觉块。
# 每块独占一段 + 段间空行，正文就退化成 25 页流水账。这里做三件事把版面压回可读：
#   ① 过滤幻觉与纯语气应答   ② 同一发言人的相邻块合并   ③ 极短插话内联进前一段
# 只作用于成稿渲染，不改 payload——转写缓存、srt/vtt/rttm 都还按原始粒度走。

# 纯语气字：整块只由这些字（含标点）构成即视为无信息应答
_CJK_FILLER_CHARS = "嗯啊哦呃唉呀诶嘛噢哎欸哪吧呢哈嘿額额"
# 低信息口头语：整块等于其中之一才丢，不做子串匹配（「就是说」出现在长句里是正常表达）
_LOW_INFO_FRAGMENTS = frozenset({
    "就是", "那么", "这个", "然后", "所以说",
    "反正就是说", "然后呢", "就是说", "这个呢", "嗯嗯", "嗯哼", "那个",
})
# 中文素材里出现这些字符区段，基本都是把语气词/杂音误识别成外语的幻觉。
# 拉丁扩展区段（U+0100–024F、U+1EA0–1EF9）单独列出：越南语「Ừ.」「Thế nào?」这类
# 幻觉只靠「纯 ASCII 短块」规则抓不到，而正常中文技术文本几乎不用带变音符的拉丁字母。
_FOREIGN_RANGES = re.compile(
    r"[\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0e00-\u0e7f\u0100-\u024f\u1ea0-\u1ef9]")
# 拆句：只在句末标点后切（问号感叹号也算），切点保留在句子上
_SENT_SPLIT = re.compile(r"(?<=[。！？!?])")

# 合并参数：同一发言人、间隔不超过此值视为一口气说完。
# 实测（1h52m 双人通话，1017 块）：1500ms→283 块，2500ms→263 块，4000ms→255 块；
# 2500 之后收益趋平（再放 1500ms 只多压 3%），而阈值越大越容易把「停两秒换气」
# 和「真的另起一段」混为一谈，所以取 2500 而不是继续往上堆。
TURN_MERGE_GAP_MS = 2500
# 短插话判定：字符数与时长同时满足才算「嗯」「对」这类应答，避免把真发言折掉
SHORT_TURN_MAX_CHARS = 8
SHORT_TURN_MAX_MS = 2500
# 单个发言块超过此字数就按句切段：合并后动辄上千字，不切会糊成一片
READABLE_PARA_CHARS = 200


def is_noise_text(text: str) -> bool:
    """整块是否为「无信息噪声」：外语幻觉 / 纯语气字 / 低信息口头语。

    只判整块，不做子串删除——成稿要能对着原话核，句子中途的语气词留着无妨，
    整块只剩语气词才是版面噪声。
    """
    return _noise_kind(text) is not None


def _noise_kind(text: str):
    """噪声分类，决定这块该怎么处置；不是噪声返回 None。

    区分已知的外语应答音、可内联的语气词和有实际含义的回答。
    例如「嗯。」可以内联到前一段，「对。」和「好。」必须保留。
    """
    core = re.sub(r"^#+\s*", "", (text or "").strip()).strip("。，、！？…·~～ 　")
    if not core:
        return "empty"
    # 缩写、专名和混合语种的长句都可能是有效回答。只过滤已知应答音。
    if _FOREIGN_RANGES.search(core) and core.rstrip(".!?").casefold() in {
            "うん", "ええ", "네", "어", "ừ", "อือ"}:
        return "hallucination"
    # “ERP”“OK”一类短回答不能按字数丢掉。
    # 判断前先剥掉 # 标记与标点——「# Ah # ah.」去掉符号后是「Ah  ah」，
    # 只按原串匹配会漏进成稿（实测残留过）。
    latin = re.sub(r"[#\s.!?'\",~-]+", "", core)
    if latin.casefold() in {"ah", "ahah", "uh", "um", "mhm", "hmm"}:
        return "hallucination"
    # 去标点后什么都不剩：整块只有符号
    if not re.sub(r"[\W_]+", "", core):
        return "empty"
    if re.fullmatch(f"[{_CJK_FILLER_CHARS}]+", core):
        # 纯语气应答：可以内联进前一段保留归属
        return "filler"
    if core in _LOW_INFO_FRAGMENTS:
        # 「那么」「这个」这类口头语：没有回应语义，内联反而添乱
        return "fragment"
    return None


def _split_sentences(text: str) -> list:
    """按句末标点切句；无标点的整块原样返回一条，不猜切点。

    内联插话 `〔名字：嗯。〕` 里的句号不参与切分——切开会把 `〔说话人0：那现。`
    和 `〕` 分到两段，成稿里出现孤零零的右括号，读者以为漏字。
    实现：先把括号内容替换成占位符，切完再换回来。
    """
    held = []

    def _stash(m):
        held.append(m.group(0))
        return f"\x00{len(held) - 1}\x00"

    masked = re.sub(r"〔[^〕]*〕", _stash, text or "")
    parts = [s for s in _SENT_SPLIT.split(masked) if s.strip()]
    return [re.sub(r"\x00(\d+)\x00", lambda m: held[int(m.group(1))], s) for s in parts]


def _is_complete_utterance(text: str) -> bool:
    """是否以句末标点收尾——用来区分「完整应答」与「被打断的半句」。

    实测反例：「但是呢，他们两。」「〔说话人0：那现。」这类是长句被 VAD 切断的
    前半个词，本身不是应答。把它们当插话内联进别人的发言里，等于把真内容藏起来、
    还伪造了归属关系。只有说完的短句才允许内联。
    """
    return bool(re.search(r"[。！？!?…]$", (text or "").strip()))


# 句首/子句首的语气词 + 逗号：只在这个位置删才安全。
# 不能全局删「啊」——「好啊，我们走」里的「啊」是语气助词，删掉会改语义；
# 而句首的「啊，他联系了我」纯属口头起头。实测 1017 块里 193 块命中，字数减 1.4%，
# 误伤用例（「这个方案啊，需要确认」「唉呀妈呀」）全部不受影响。
_LEADING_FILLER = re.compile(rf"(?:^|(?<=[。！？，、；：…]))[{_CJK_FILLER_CHARS}]+[，、]\s*")


def strip_fillers(text: str) -> str:
    """删句首语气词。只动子句开头，句中语气词保留（那里可能是语义的一部分）。"""
    return _LEADING_FILLER.sub("", text or "")


def build_turns(lines, merge_gap_ms: int = TURN_MERGE_GAP_MS,
                short_chars: int = SHORT_TURN_MAX_CHARS,
                short_ms: int = SHORT_TURN_MAX_MS,
                drop_noise: bool = True) -> list:
    """把逐句块重排成可读的发言块列表。

    三步，顺序不能换：
      ① 分流噪声：幻觉与口头语直接丢，纯语气应答留着走下一步（它有归属意义）
      ② 极短异人应答内联进前一段，形如「〔王总：嗯〕」——保留信息与归属，
         同时消掉一次视觉换行；条件苛刻（又短又快），宁可漏折不可错折
      ③ 同一发言人的相邻块合并成一个大发言块

    inline 记录内联的插话数，origins 记录每条发言在最终文本中的起始偏移和原始行号。
    """
    items = []
    for index, l in enumerate(lines or []):
        if not drop_noise and l.get("review_added"):
            continue
        text = ((l.get("raw_text") if not drop_noise else None) or l.get("text") or "").strip()
        if not text:
            continue
        # 先清语气词再判噪声：「嗯，那么。」清完是「那么。」，才够格当噪声丢掉；
        # 反过来先判后清，这种块会漏过过滤、最后以「那么。」单独占一段（实测 4 例）
        if drop_noise:
            text = strip_fillers(text)
        kind = _noise_kind(text) if drop_noise else None
        if kind in ("hallucination", "empty", "fragment"):
            continue
        start, end = int(l.get("start_ms", 0)), int(l.get("end_ms", 0))
        is_filler = kind == "filler"
        items.append({
            "spk": l.get("spk"),
            "name": l.get("spk_name") or f"说话人{l.get('spk')}",
            "start_ms": start, "end_ms": end,
            "text": text, "inline": 0, "filler": is_filler, "origins": [(0, index)],
            # 「短」之外还要「说完且无内部停顿」才够格当插话：被打断的半句
            # （「但是呢，他们两。」）不算应答，带逗号说明话没说完。
            # 纯语气应答天然满足这些条件，单独放行。
            "short": (is_filler or
                      (len(text) <= short_chars and (end - start) <= short_ms
                       and _is_complete_utterance(text)
                       and not re.search(r"[，、；：]", text))),
        })

    if not drop_noise and merge_gap_ms == 0:
        return items

    def append_turn(prev, item, inline=False):
        # 跨段保留原始行号及其在成稿中的起点，避免同文异人串标。
        offset = len(prev["text"])
        prev["origins"].extend((offset + pos, idx) for pos, idx in item["origins"])
        prev["text"] += f"〔{item['name']}：{item['text']}〕" if inline else item["text"]
        prev["end_ms"] = max(prev["end_ms"], item["end_ms"])
        prev["inline"] += item["inline"] + int(inline)

    folded = []
    for i, it in enumerate(items):
        prev = folded[-1] if folded else None
        nxt = items[i + 1] if i + 1 < len(items) else None
        if it["short"] and prev is not None:
            # A：与前一块同一人 → 直接并进去，不当插话
            if prev["spk"] == it["spk"] and it["start_ms"] - prev["end_ms"] <= merge_gap_ms:
                append_turn(prev, it)
                continue
            # B：异人短应答，且后一块回到 prev 的发言人 → 内联，不打乱发言主线。
            # 判据用起点而非终点：prev 可能是前一阶段刚合并出来的大块，end_ms 已被
            # 拉长到远超插话的位置（实测 43s 的块 end=43147，插话 end=42404），
            # 拿 end_ms 比会让条件恒假、插话全部漏折。
            if (nxt is not None and prev["spk"] == nxt["spk"] != it["spk"]
                    and prev["start_ms"] <= it["start_ms"] <= prev["end_ms"] + merge_gap_ms
                    and nxt["start_ms"] - it["end_ms"] <= merge_gap_ms):
                append_turn(prev, it, inline=True)
                continue
        folded.append(it)

    merged = []
    for it in folded:
        prev = merged[-1] if merged else None
        if (prev is not None and prev["spk"] == it["spk"]
                and it["start_ms"] - prev["end_ms"] <= merge_gap_ms):
            append_turn(prev, it)
        else:
            merged.append(it)
    return merged


def speaker_summary(payload: dict) -> str:
    """会议原文顶部的发言概览：谁在场、各说了多久、什么时候开口。

    为什么放在原文里而不是另出报告：提炼纪要的人是拿着这份 md 工作的，
    "谁占了 60% 的发言、谁只说了两句"是会直接改变纪要权重与责任归属判断的
    信息，放在同一份文本里才不会被漏读。
    """
    lines = [l for l in (payload.get("lines") or []) if (l.get("text") or "").strip()]
    if len({(l.get("spk_name") or l.get("spk")) for l in lines}) < 2:
        return ""      # 单人素材没有对比意义，不占版面
    agg = {}
    for l in lines:
        key = l.get("spk_name") or f"说话人{l.get('spk')}"
        d = agg.setdefault(key, {"n": 0, "ms": 0,
                                 "first": int(l.get("start_ms", 0)),
                                 "last": int(l.get("end_ms", 0))})
        d["n"] += 1
        d["ms"] += max(0, int(l.get("end_ms", 0)) - int(l.get("start_ms", 0)))
        d["first"] = min(d["first"], int(l.get("start_ms", 0)))
        d["last"] = max(d["last"], int(l.get("end_ms", 0)))
    total = sum(d["ms"] for d in agg.values()) or 1
    rows = ["## 发言概览", ""]
    for key, d in sorted(agg.items(), key=lambda kv: -kv[1]["ms"]):
        rows.append(f"- {key}：{d['n']} 段，累计 {_fmt_dur(d['ms'])}，"
                    f"占 {d['ms'] * 100 // total}%（{_fmt_dur(d['first'])} 起，"
                    f"至 {_fmt_dur(d['last'])}）")
    ov = payload.get("overlaps") or []
    if ov:
        ms = sum(max(0, int(o.get("end_ms", 0)) - int(o.get("start_ms", 0))) for o in ov)
        rows.append(f"- 重叠语音（两人以上同时说话）：{len(ov)} 处，累计 {_fmt_dur(ms)}")
    return "\n".join(rows) + "\n\n"


def meeting_md(payload: dict, stem: str, low_conf: float = None,
               merge_gap_ms: int = TURN_MERGE_GAP_MS,
               drop_noise: bool = True) -> str:
    """会议模式：会议原文——按时间顺序完整转写，每个发言块带 [分:秒] 时间戳与说话人标签
    （pyannote 分离可靠后恢复标签；--names 提供人名映射时显示真实姓名）
    供对照审核与纪要提炼；正式纪要由会话内 AI 按 meeting-notes-expert 模板从原文提炼
    low_conf 给定时，置信度低于它的段落行尾加【待校对】（置信度只有 AED/Qwen 产出，
    云端与旧缓存缺该字段则不标记）

    版面按「发言块」而不是「逐句块」组织（见 build_turns）：同一人连续说的话合并成一个
    段落，极短插话内联成〔名字：嗯〕，纯语气与外语幻觉块丢弃。首行固定是
    `[mm:ss] 名字：文本`，续段是缩进段落——下游纪要校验器按这个前缀抓发言人归属，
    形态不变才不会打断提炼链路。
    """
    lines = payload.get("lines") or []
    low_ids = {i for i, row in enumerate(lines) if low_conf is not None
               and row.get("confidence") is not None and float(row["confidence"]) < low_conf}
    turns = build_turns(lines, merge_gap_ms=merge_gap_ms,
                        drop_noise=drop_noise)
    body = []
    for tn in turns:
        text = tn["text"]
        # 长发言按句切成多段：单块超过阈值时首段带标签，其余续段独立成段。
        # 不切的话 1000 字以上的发言块会糊成一片，读者定位不到中途的内容。
        sents = _split_sentences(text) if drop_noise else [text]
        paras, cur = [], ""
        for s in sents:
            if cur and len(cur) + len(s) > READABLE_PARA_CHARS:
                paras.append(cur)
                cur = s
            else:
                cur += s
        if cur:
            paras.append(cur)
        positions = {pos for pos, idx in tn["origins"] if idx in low_ids}
        offset = 0
        for i, p in enumerate(paras):
            mark = "　【待校对】" if any(offset <= pos < offset + len(p) for pos in positions) else ""
            head = f"[{_fmt_ts(tn['start_ms'])}] {tn['name']}：" if not i else ""
            body.append(head + p + mark)
            offset += len(p)
    joined = "\n\n".join(body) if body else "（未检测到语音）"
    # 原文只放发言本体，不带「发言概览」统计块（2026-12-07 用户裁决）。
    # 概览里的段数/占比/重叠时长属于分析结论，混在逐字原文里会让读者把统计
    # 当原文的一部分引用；需要时由 speaker_summary() 单独调用，不默认进成稿。
    return f"# 会议原文：{stem}\n\n{joined}\n"


def render_docx(md_path: Path, docx_path: Path):
    """原文始终按字面保留，缺失 Word 依赖或写入失败时向调用方报告。"""
    from word_layout import render_word
    render_word(md_path, docx_path, transcript=True)


def _with_review_lines(lines, additions):
    """只在可读稿补入已确认的句中短答。原轨及缓存顺序不变，显示名取自本次改名。"""
    if not isinstance(additions, list):
        raise ValueError("短句补录结果必须是列表")
    names = {s["spk"]: s.get("spk_name") for s in lines if type(s.get("spk")) is int}
    merged = [dict(s) for s in lines]
    for row in additions:
        if not isinstance(row, dict):
            raise ValueError("短句补录格式无效")
        spk, text = row.get("spk"), row.get("text")
        start, end = row.get("start_ms"), row.get("end_ms")
        if (type(spk) is not int or spk not in names or type(start) is not int or type(end) is not int
                or start < 0 or not 0 < end - start <= 2500 or not isinstance(text, str)
                or not re.fullmatch(r"[\u3400-\u9fff][。！？]?", text)):
            raise ValueError("短句补录的说话人、时间或文字无效")
        active = [s for s in merged if s["start_ms"] < end and s["end_ms"] > start]
        if (len(active) != 1 or active[0]["start_ms"] > start or active[0]["end_ms"] < end
                or active[0].get("spk") not in names or spk in (active[0]["spk"], active[0].get("review_spk"))
                or active[0].get("review_added")):
            raise ValueError("短句补录没有对应的主讲段或与已有发言重复")
        pos = next((i for i, s in enumerate(merged) if s["start_ms"] > start), len(merged))
        merged.insert(pos, dict(spk=spk, spk_name=names[spk], start_ms=start, end_ms=end, text=text,
                                language="Chinese", unreviewed_text="", review_added=True))
    return merged


def apply_transcript_reviews(lines, raw=False):
    """只在可读稿采用复核结果。按本次改名后的身份取名，保留原文和原说话人。"""
    names = {s.get("spk"): s.get("spk_name") for s in lines if "spk" in s}
    for line in lines:
        if raw:
            if "raw_text" in line:
                line["text"] = line.pop("raw_text")
            continue
        if "review_spk" in line:
            target = line.pop("review_spk")
            if type(target) is not int or target not in names or target == line["spk"]:
                raise ValueError("短句复核返回了无效的说话人")
            line["unreviewed_spk"] = line["spk"]
            line["unreviewed_spk_name"] = line.get("spk_name")
            line["spk"], line["spk_name"] = target, names[target]
        if "review_text" in line:
            line["unreviewed_text"] = line["text"]
            line["text"] = line.pop("review_text")


def apply_overlap_review(payload, raw=False):
    """重叠区间与文字一样保留原值，不移动原始回合、字幕或 RTTM 的边界。"""
    if not raw and "review_overlaps" in payload:
        payload["unreviewed_overlaps"] = payload.get("overlaps", [])
        payload["overlaps"] = payload.pop("review_overlaps")


def transcribe_and_write_article(stem_dir: Path, stem: str, force: bool,
                                 meeting: bool = False, opts: dict = None,
                                 media_dir: Path | None = None) -> str:
    """人声 wav -> qwen_asr 转写 -> md（转写文稿/会议原文）-> 内置 Word 排版
    opts 键：threshold / diarize_engine / hotwords / names / srt / engine / extra / verbose
    media_dir：素材所在目录，仅用于发现落在那里的纪要（默认 None 时只查工作子目录）
    返回 'done' / 'skip' / 'novoice' / 'redocx'（md 已在，仅补排版）"""
    opts = opts or {}
    # 命名统一走 output_stem()：主题模式出「原文-<主题>-<日期>」，否则沿用旧名。
    # 这里只有 stem 字符串，故按名字里的日期还原口径（与 topic_date_stem 同一正则）。
    out_stem = opts.get("_output") or output_stem(Path(stem), bool(meeting or opts.get("split_channels")),
                           opts.get("topic"))
    md_path = stem_dir / f"{out_stem}.md"
    docx_path = stem_dir / f"{out_stem}.docx"
    srt_path = stem_dir / f"{out_stem}.srt"
    vtt_path = stem_dir / f"{out_stem}.vtt"
    rttm_path = stem_dir / f"{out_stem}.rttm"
    # 要字幕但字幕还没出：不能直接 skip，交给下面命中缓存后走"只补对齐"通道。
    # 否则 --srt 在已处理素材上完全无声失效（首次运行后补字幕永远拿不到文件）。
    # srt 与 vtt 各自独立判定：只缺 vtt 时要补一次对齐，不能因为 srt 在就跳过。
    # rttm 不依赖对齐，补它的成本是纯文本写盘（缓存里有 lines 就够）。
    needs_srt = (opts.get("_new_subs") or (opts.get("srt") and not srt_path.exists())
                 or (opts.get("vtt") and not vtt_path.exists())
                 or (opts.get("rttm") and not rttm_path.exists()))
    refresh = opts.get("_refresh", True)
    supplement = md_path.exists() and not refresh and not force
    if supplement and not needs_srt and not opts.get("include_transcript"):
        if docx_path.exists():
            return "skip"
        print(f"[补排版] {stem}：md 已在，仅补 Word")
        render_docx(md_path, docx_path)
        return "redocx"
    snapshot_only = supplement and not needs_srt
    if snapshot_only:
        opts = dict(opts, srt=False, vtt=False, rttm=False)
    vocals = stem_dir / "人声.wav"
    # demucs 在静音段输出低电平伪影（非真静音），VAD 能量门限会失效切不出段——
    # 先过噪声门：低于 -40dB 归零、人声直通，恢复段间真静音（实测 VAD 1 段 → 2 段）
    vocals_asr = stem_dir / "人声_转写用.wav"
    normalized = stem_dir / ".av-loudness.json"
    levels = {}
    if force or not vocals_asr.exists() or not normalized.exists():
        print(f"[噪声门] {stem}：agate 清理分离伪影")
        _ffmpeg_outputs(vocals, [(["-af", "agate=threshold=-40dB:ratio=99:attack=2:release=100"],
                                  vocals_asr)])
        # 响度归一化紧跟噪声门：两者都改波形，放在一起只解码一遍；
        # 条件触发（明显偏小才做），结果写进缓存键避免与未归一化的旧缓存混用
        active = maybe_normalize_loudness(vocals_asr, stem, levels=levels)
        if active:
            levels.clear()  # 归一化已改写波形，不能复用之前的分位电平。
        _write_json(normalized, {"active": active})
    if state.read_state(normalized).get("active"):
        opts = dict(opts, loudnorm=True)

    print(f"[转写] {stem}：说话人分离转写中（首次较慢；命中缓存直接复用）")
    # 降噪评估：粗估信噪比并给建议。不自动开降噪——实测白噪声场景无收益甚至更差，
    # 只在真实低信噪素材上才值得试，所以给提示而不是替用户决定。
    snr = levels["snr"] if "snr" in levels else estimate_snr_db(vocals_asr)
    if snr is not None and snr < 15:
        print(f"[提示] {stem}：估计信噪比约 {snr:.0f} dB（偏低），可试 --denoise；"
              f"但白噪声场景实测无收益，仅真实含 BGM/强噪素材值得试", file=sys.stderr)
    if not snapshot_only:
        for suffix in (".srt", ".vtt"):
            vocals_asr.with_suffix(suffix).unlink(missing_ok=True)
    payload = None
    if opts.get("split_channels"):
        payload = split_channels_payload(stem_dir, force, opts)
        if payload is None:
            print("[提示] --split-channels 需要立体声素材，本次源是单声道，按普通模式处理",
                  file=sys.stderr)
    if payload is None:
        payload = call_asr(vocals_asr, opts, force)
    # 缓存一直保留常规轨。只有可读稿和相应的逐段响应使用有证据的抢话校对。
    raw = bool(opts.get("raw_transcript"))
    if "review_lines" in payload:
        additions = [] if raw else payload["review_lines"]
        payload = dict(payload, lines=_with_review_lines(payload.get("lines") or [], additions))
    apply_transcript_reviews(payload.get("lines") or [], raw)
    apply_overlap_review(payload, raw)
    payload = state.correct(payload, opts.get("corrections"))
    if opts.get("include_transcript"):
        # 交付本次改名、纠错和声道合并后的内容，不让调用方猜识别缓存文件名。
        opts["runtime"]["transcript"] = {
            key: payload[key] for key in ("schema_version", "engine", "lines", "segments", "speakers",
                                          "overlaps", "unreviewed_overlaps", "text")
            if key in payload}
    if (opts.get("corrections") or opts.get("split_channels")) and payload.get("sentences"):
        write_cached_subtitles(payload["sentences"], opts, stem_dir, vocals_asr.stem)
    if opts.get("runtime", {}).get("asr") == "inference" and payload.get("_runtime"):
        opts["runtime"].update(payload["_runtime"])
    if snapshot_only:
        if not docx_path.exists():
            render_docx(md_path, docx_path)
            return "redocx"
        return "skip"
    # 说话人结果自检：默认 campp 在语音段不足 2 段时会跳过聚类，把所有人归到说话人 0；
    # 这时给出可执行的下一步，而不是让用户拿着错误的单一说话人继续用
    spk_ids = {l.get("spk") for l in (payload.get("lines") or [])}
    if (len(spk_ids) <= 1 and not meeting and not opts.get("no_diarize")
            and opts.get("engine") != "cloud"
            and opts.get("diarize_engine") != "pyannote" and not opts.get("names")):
        print("[提示] 本次只输出 1 个说话人：campp 声纹聚类在语音段不足时会跳过聚类。"
              "如需区分说话人，可加 --meeting 或 --diarize-engine pyannote 并用 --force 重跑",
              file=sys.stderr)
    use_labels = meeting or bool(opts.get("split_channels"))
    md_body = (meeting_md(payload, stem, opts.get("low_conf_mark"),
                          drop_noise=not raw, merge_gap_ms=0 if raw else TURN_MERGE_GAP_MS)
               if use_labels else transcript_md(payload, stem))
    if not md_body:
        return "novoice"
    # rttm 直接从 payload.lines 写（不转存子进程产物）：缓存命中时子进程没跑，
    # lines 却是每次都有的，一份数据源覆盖"首次运行"与"事后补文件"两条路径
    if opts.get("rttm"):
        n = write_rttm(payload.get("lines"), rttm_path, out_stem)
        if n:
            print(f"[说话人日志] {stem}：RTTM 已生成（{n} 行）→ {rttm_path.name}")
        else:
            print(f"[提示] {stem}：本次结果没有说话人标签，未写 RTTM", file=sys.stderr)
    # qwen_asr 产出的字幕转移到本次输出名（srt 与 vtt 各自独立搬运）
    for ext, want in ((".srt", opts.get("srt")), (".vtt", opts.get("vtt"))):
        if not want:
            continue
        raw = vocals_asr.with_suffix(ext)
        if not raw.is_file():
            raise RuntimeError(f"未生成请求的 {ext}，请检查对齐模型。转写缓存已保留")
        raw.replace(stem_dir / f"{out_stem}{ext}")
    if supplement:
        return "resrt"
    # 先生成完整的两份成稿，排版失败不会把旧 Word 与新 Markdown 混在一起。
    with tempfile.TemporaryDirectory(dir=stem_dir, prefix=".render-") as temp:
        folder = Path(temp)
        draft = folder / md_path.name
        draft.write_text(md_body, encoding="utf-8")
        render_docx(draft, folder / docx_path.name)
        (folder / docx_path.name).replace(docx_path)
        draft.replace(md_path)
    print(f"[排版] {stem}：Word 已生成")
    # 纪要不是管线产物（会话内 AI 按模板写），但同目录若已有纪要，顺手导出结构化 JSON
    # 并跑一次质量校验：这一步把「给人看的纪要」和「给程序用的字段」接上，
    # 也让格式违规在交付前就暴露，而不是等人工发现。
    # 素材目录按调用方传入：纪要按照交付规则落在录音目录，与是否 --flat 无关。
    if not opts.get("docx_only"):
        handle_minutes_sidecars(stem_dir, media_dir, out_stem, md_path)
    return "done"


# 纪要旁挂四步（发现 → 校验 → 查重 → 清洗）移到 tools/minutes_sidecar.py：
# 它们与转写本身无关，每步都只是调 tools/ 下的独立脚本，独立成模块更便于测试。
# tools_dir 与子进程环境由这里注入。
from minutes_sidecar import MinutesSidecar, find_minutes as _find_minutes  # noqa: E402

_minutes_sidecar = MinutesSidecar(SCRIPT_DIR / "tools", env_factory=child_env)


def handle_minutes_sidecars(stem_dir: Path, media_dir: Path | None,
                            out_stem: str, source_md: Path) -> None:
    """纪要旁挂处理总入口。委托给 tools/minutes_sidecar.py。"""
    _minutes_sidecar.handle(stem_dir, media_dir, out_stem, source_md)


def _check_minutes_dup(minutes: Path) -> None:
    """纪要跨节重复自检。委托给 tools/minutes_sidecar.py。"""
    _minutes_sidecar.check_dup(minutes)


def _clean_delivered_minutes(minutes: Path) -> None:
    """交付稿清洗。委托给 tools/minutes_sidecar.py。"""
    _minutes_sidecar.clean(minutes)


def _is_under(path: Path, root: Path) -> bool:
    """path 是否位于 root 之下（含 root 本身）；解析失败时按字面比较"""
    try:
        p = path.resolve()
    except OSError:
        p = path
    return p == root or root in p.parents


def probe_channels(media: Path) -> int:
    """取音频流声道数；读不到返回 0"""
    out = run_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
                      "-show_entries", "stream=channels", "-of", "csv=p=0", str(media)])
    try:
        return int(out.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0


def split_channels_payload(stem_dir: Path, force: bool, opts: dict):
    """按声道分轨转写：左右声道各转一遍，把声道号直接当说话人编号再按时间轴合并。

    适用的素材形态是双人分声道录制（电话录音、双麦、部分会议系统）——这类素材本可
    靠声道区分说话人，而原先 qwen_asr 会先 mean(axis=1) 下混成单声道，白丢这层信息，
    只能退回声纹聚类。返回 None 表示源不是立体声，调用方应回退普通路径。
    """
    src = stem_dir / "人声_转写用.wav"
    if probe_channels(src) < 2:
        return None
    ch_paths = [stem_dir / "声道_0.wav", stem_dir / "声道_1.wav"]
    if force or not all(p.exists() for p in ch_paths):
        print("[分轨] 按声道拆成两路单声道，分别转写")
        _ffmpeg_outputs(src, [(["-map", "[l]"], ch_paths[0]), (["-map", "[r]"], ch_paths[1])],
                        ["-filter_complex", "channelsplit=channel_layout=stereo[l][r]"])
    # 声道号就是说话人号：人名必须按声道号取，不能让子进程内 campp 聚类的
    # spk_name 透传过来——单声道分轨里说话人恒为 0，两路都会拿到 names[0]，
    # 结果「李四」的发言被标成「张三」（实测）
    name_map = _parse_names(opts.get("names"))
    lines, sentences = [], []
    for idx, p in enumerate(ch_paths):
        if (wav_rms_db(p) or -999) < -60:      # 整条声道接近静音，跳过
            continue
        payload = call_asr(p, opts, force, tag=f"ch{idx}")
        for cue in payload.get("sentences") or []:
            sentences.append(dict(cue, spk=idx, spk_name=name_map.get(idx)))
        for ln in (payload.get("lines") or []):
            item = dict(ln)
            item["spk"] = idx                  # 声道号即说话人号
            item["spk_name"] = name_map.get(idx)
            lines.append(item)
    lines.sort(key=lambda x: x.get("start_ms", 0))
    sentences.sort(key=lambda x: x.get("start_ms", 0))
    return {"lines": lines, "sentences": sentences}


def _parse_names(names) -> dict:
    """把 '0=张三,1=李四' 解析成 {0: '张三', 1: '李四'}；非法项忽略"""
    out = {}
    for part in str(names or "").split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        try:
            out[int(k.strip())] = v.strip()
        except ValueError:
            continue
    return out


def apply_name_overrides(payload: dict, names) -> dict:
    """按当前 --names 覆盖 lines 的显示名，就地改并返回同一 payload。

    改名不进缓存键（见 asr_cache_name），所以缓存里的 spk_name 反映的是「上次跑时的
    names 或声纹库身份」，不能直接当本次结果。这里以 spk 下标为准重算：
    1. 本次给了 names 的说话人 → 用 names 的值；
    2. 没给的 → 回落到声纹库身份（spk_db_name），再回落到缓存里原有的 spk_name；
    3. 显式给了空串视为「去掉名字」，回落到编号显示。

    声纹库身份单独存在 spk_db_name 里（qwen_asr.py 写入），正是为了让这一步可逆：
    先把 names 加进去、后来去掉，仍能还原出库里认出的那个人。
    """
    name_map = _parse_names(names)
    lines = (payload.get("lines") or []) + (payload.get("sentences") or [])
    if not name_map:
        # 本次不指定名字：还原成声纹身份（若有），否则保留缓存里的原值
        for ln in lines:
            db_name = ln.get("spk_db_name")
            if db_name is not None:
                ln["spk_name"] = db_name
        return payload
    for ln in lines:
        spk = ln.get("spk")
        if isinstance(spk, int) and spk in name_map:
            ln["spk_name"] = name_map[spk] or None
    return payload


def separate_one(media: Path, out_dir: Path, force: bool, do_asr: bool = True,
                 meeting: bool = False, opts: dict = None,
                 no_separate: bool = False) -> str:
    opts = dict(opts or {})
    stem_dir = out_dir / media.stem
    is_audio = media.suffix.lower() in AUDIO_EXTS
    separated = (stem_dir / "人声.wav").exists() and (stem_dir / "背景音.wav").exists()
    # 分离模型纳入幂等判定：同一目录若换过模型，要按新模型重跑，不能直接复用旧产物
    demucs_model = opts.get("demucs_model") or "htdemucs"
    marker = stem_dir / ".demucs_model"
    same_model = marker.is_file() and marker.read_text(encoding="utf-8").strip() == demucs_model
    # 成稿名与出稿侧共用同一规则：幂等判定按名字找 md/docx，两边拼法不一致
    # 会让带主题出稿的素材每次重跑都被判成"没做过"，白走一遍分离与识别。
    out_stem = output_stem(media, bool(meeting or opts.get("split_channels")),
                           opts.get("topic"))
    stamp = stem_dir / (".av-job-" + state.digest(out_stem)[:20] + ".json")
    previous = state.read_state(stamp)
    resolved_extra, cloud_model = resolve_asr_extra(opts.get("engine"), opts.get("extra"))
    job = state.job_key(dict(opts, meeting=meeting, extra=resolved_extra,
                             engine=_cache_engine(opts.get("engine"), cloud_model)))
    opts["_output"] = out_stem
    opts["_refresh"] = previous.get("job") != job
    requested = ["." + key for key in ("srt", "vtt", "rttm") if opts.get(key)]
    extensions = [".docx", *requested]
    md = stem_dir / (out_stem + ".md")
    dest = media.parent if opts.get("flat") else stem_dir
    if do_asr:
        if opts.get("flat"):
            for ext in extensions:
                target = dest / (out_stem + ext)
                if target.exists() and previous.get("published", {}).get(ext) != state.file_hash(target):
                    raise RuntimeError(f"平铺目标已存在且归属不明或已手工修改，已保留 {target}")
        ready = md.is_file() and (dest / (out_stem + ".docx")).is_file()
        for ext in requested:
            expected = state.digest([job, state.alignment_key(opts) if ext != ".rttm" else None])
            if previous.get("extras", {}).get(ext) != expected:
                opts["_new_subs"] = True
            if not (dest / (out_stem + ext)).is_file():
                opts["_new_subs"] = True
                ready = False
        all_done = ready and not opts["_refresh"] and not opts.get("_new_subs")
        if not force and (opts["_refresh"] or not md.is_file()):
            for ext in (".md", ".docx"):
                target = stem_dir / (out_stem + ext)
                if target.is_file() and state.file_hash(target) != previous.get("files", {}).get(ext):
                    raise RuntimeError(f"已有手工修改，已保留 {target}，请换输出目录")
    else:
        all_done = (stem_dir / "人声.wav").exists() if no_separate or opts.get("split_channels") else separated and same_model
    if do_asr and opts.get("flat") and not opts["_refresh"] and not force:
        for ext in extensions:
            src = stem_dir / (out_stem + ext)
            if ext == ".docx" and not (dest / src.name).exists() and src.is_file():
                state.publish_flat(src, dest / src.name)
                previous.setdefault("published", {})[ext] = state.file_hash(src)
                _write_json(stamp, previous)
    # 旧任务可能只留下底稿，音轨和识别缓存均已清理。补 Word 无需再处理音频。
    if (do_asr and not force and not opts["_refresh"] and md.is_file()
            and not opts.get("_new_subs") and not opts.get("include_transcript")
            and not (dest / md.with_suffix(".docx").name).exists()):
        word = md.with_suffix(".docx")
        render_docx(md, word)
        previous.setdefault("files", {})[".docx"] = state.file_hash(word)
        if opts.get("flat"):
            state.publish_flat(word, dest / word.name)
            previous.setdefault("published", {})[".docx"] = previous["files"][".docx"]
        _write_json(stamp, previous)
        if opts.get("clean"):
            clean_intermediates(stem_dir)
        return "redocx"
    if all_done and not force and not opts.get("include_transcript"):
        if do_asr:
            handle_minutes_sidecars(stem_dir, media.parent, out_stem, md)
            if opts.get("clean"):
                clean_intermediates(stem_dir)
        return "skip"
    stem_dir.mkdir(parents=True, exist_ok=True)

    # 音轨预检：无音轨的文件要到拆轨阶段才失败，而 ffmpeg 的原始输出会把真原因埋在末尾，
    # 这里提前给出可理解的结论
    codec = probe_audio_codec(media)
    if not codec:
        what = ("音频文件无法解析音轨（可能损坏或不是有效音频）" if is_audio
                else "视频里没有音轨")
        raise AudioTrackMissing(what)

    # 1) FFmpeg 拆轨（仅视频输入；音频输入源即完整音频，跳过）
    if not is_audio:
        video_out = stem_dir / f"无声视频{media.suffix}"
        audio_ext = AUDIO_EXT.get(codec, ".mka")
        audio_out = stem_dir / f"完整音轨{audio_ext}"
        tracks = []
        if force or not video_out.exists():
            print(f"[拆轨] {media.name}：提取视频流（无损 copy）")
            tracks.append((["-an", "-c:v", "copy"], video_out))
        if force or not audio_out.exists():
            print(f"[拆轨] {media.name}：提取完整音轨（无损 copy）")
            tracks.append((["-vn", "-c:a", "copy"], audio_out))
        _ffmpeg_outputs(media, tracks)

    # 2) Demucs 人声/背景音分离（--no-separate 时跳过：纯人声音频直接转码为人声.wav 供下游复用）
    if no_separate or opts.get("split_channels"):
        # 分轨模式必须跳过 Demucs：它按立体声混音做人声分离，会打破左右声道的独立性，
        # 而分轨的全部价值就在于两路声道各自干净
        vocals_out = stem_dir / "人声.wav"
        if force or not vocals_out.exists():
            why = "分轨模式跳过分离" if opts.get("split_channels") else "跳过人声分离"
            print(f"[转码] {media.name}：{why}，直接转 44.1kHz wav")
            # 分轨模式不能写 -ac 2：单声道源会被复制成两路相同内容，下游 probe 到
            # 2 声道就照转两遍，文本整体重复还凭空造出第二个说话人（实测）。
            # 保留原声道数，让 split_channels_payload 的声道判定看到真实布局。
            ch_args = [] if opts.get("split_channels") else ["-ac", "2"]
            _ffmpeg_outputs(media, [([*ch_args, "-ar", "44100"], vocals_out)])
    elif force or not separated or not same_model:
        # demucs 未装时立即给出可读结论。否则 subprocess 只会抛 FileNotFoundError
        # [WinError 2]，看不出缺的是 demucs 还是 ffmpeg，整批素材都记成「失败」。
        # 抛 RuntimeError 而非 sys.exit：SystemExit 会穿透批量循环的兜底 except，
        # 直接终止整批（其它素材连试都不试）。
        if find_tool("demucs") is None:
            raise RuntimeError("找不到 demucs 命令：请先 pip install demucs，"
                               "或对纯人声素材加 --no-separate 跳过人声分离")
        demucs_bin = find_tool("demucs")
        # 分离前对原始素材粗估信噪比（分位法；校准：纯人声 25.9 dB、人声+0.15 粉噪 14.6 dB），
        # 明显纯净时提示可 --no-separate 省 Demucs。只提示不自动跳——判据是相对估计，
        # 误判的代价是转写变差，宁多跑一次分离（与已证伪的「人声/背景音能量差」判据不同）。
        probe = None if opts.get("auto_separate") else decode_16k_mono_tmp(media)
        if probe is not None:
            snr0 = estimate_snr_db(probe)
            probe.unlink(missing_ok=True)
            if snr0 is not None and snr0 >= 25:
                print(f"[提示] {media.name}：原始素材估计信噪比约 {snr0:.0f} dB（较纯净），"
                      f"可加 --no-separate 跳过 Demucs 提速")
        with tempfile.TemporaryDirectory(dir=out_dir, prefix="_demucs_") as scratch:
            tmp = Path(scratch)
            print(f"[分离] {media.name}：Demucs({demucs_model}) 人声/背景音分离（GPU，耗时随时长增长）")
            # demucs 的进度条有实际参考价值，始终实时透传（不捕获）
            # HF_HUB_OFFLINE=1：demucs 默认先试 HuggingFace 元数据（不可达时重试约 30 秒才失败回落
            # 官方源）；离线模式使其立即失败并直接走 dl.fbaipublicfiles.com 兜底，省等待
            if do_asr and meeting:
                opts["_pipeline"] = start_pipeline(opts)
            stats = run_demucs(demucs_bin, demucs_model, media, tmp, opts.get("require_gpu"))
            if opts.get("runtime") is not None:
                opts["runtime"].update(stats)
            # demucs 固定输出 vocals.wav / no_vocals.wav，移入输出目录时改成自说明中文名
            rename = {"vocals.wav": "人声.wav", "no_vocals.wav": "背景音.wav"}
            # demucs 把模型名写进输出子目录，单模型与 bag 都取实际目录名，避免硬编码
            produced = [d for d in (tmp.iterdir()) if d.is_dir()] if tmp.is_dir() else []
            src_dir = produced[0] if produced else (tmp / demucs_model)
            for f in (src_dir / media.stem).glob("*.wav"):
                shutil.move(str(f), str(stem_dir / rename.get(f.name, f.name)))
        marker.write_text(demucs_model, encoding="utf-8")
        # 曾想用「人声与背景音的能量差」自动判断素材本来就干净（好提示用户跳过分离），
        # 对照实验证明不可行：纯人声 TTS 差值 15.1 dB、人声+440Hz 背景乐 12.7 dB，
        # 两者只差 2.4 dB，该判据区分不出有没有背景，故不实现（避免给出误导性建议）。
        # 默认仍保留分离，自动判断需显式开启。

    # 3) 人声转文字 + 文章/纪要排版（--no-asr 可跳过）
    if do_asr:
        result = transcribe_and_write_article(stem_dir, media.stem, force, meeting, opts,
                                              media_dir=media.parent)
        if result in ("done", "redocx", "resrt"):
            if result == "resrt" and not (stem_dir / (out_stem + ".docx")).exists():
                render_docx(md, md.with_suffix(".docx"))
            if opts.get("flat"):
                flatten_outputs(stem_dir, media, out_stem, extensions)
            record = {"job": job, "extras": {}, "files": {}, "published": previous.get("published", {})}
            if result in ("resrt", "redocx"):
                record["files"] = previous.get("files", {})
                if (result == "redocx" or ".docx" not in record["files"]) and md.with_suffix(".docx").is_file():
                    record["files"][".docx"] = state.file_hash(md.with_suffix(".docx"))
            else:
                for ext in (".md", ".docx"):
                    target = stem_dir / (out_stem + ext)
                    if target.is_file():
                        record["files"][ext] = state.file_hash(target)
            for ext in extensions:
                target = dest / (out_stem + ext)
                if target.is_file():
                    if opts.get("flat"):
                        record["published"][ext] = state.file_hash(target)
                    record["extras"][ext] = state.digest([job, state.alignment_key(opts) if ext != ".rttm" else None])
            _write_json(stamp, record)
            if opts.get("clean"):
                clean_intermediates(stem_dir)
        return result
    return "done"


def env_default(name: str, choices: tuple, fallback: str) -> str:
    """参数默认值可由环境变量指定（取值非法时回落 fallback 并提示）。

    让「本机只走云端」这类机器级偏好通过 ASR_ENGINE=cloud 生效，而不改公开仓库
    的离线默认值；命令行显式传参优先级更高。"""
    v = (os.environ.get(name) or "").strip().lower()
    if not v:
        return fallback
    if v in choices:
        return v
    print(f"[提示] 环境变量 {name}={v} 不在 {choices} 中，已按默认 {fallback} 处理",
          file=sys.stderr)
    return fallback


def watch_dir(watch_dir: Path, passthrough: list, poll_s: float = 5.0) -> int:
    """目录监视：新素材落盘稳定后自动跑一次管线。

    为什么用轮询而不是 watchdog：只多一个依赖就能省掉一个依赖，5 秒粒度对
    「录完自动转写」这种场景完全够用，且轮询在 Windows 网络盘上比 inotify 类
    机制可靠（后者在 SMB 上常丢事件）。

    稳定性判据：文件大小连续两次采样相同且非零。这一条就很管用——正在拷贝的
    文件大小会变，拷贝完才稳定；也顺带跳过 0 字节的占位文件。

    幂等性复用现有机制：已处理的素材由管线自己的 md/docx 存在判定与缓存键跳过，
    这里不重复实现，只负责「发现新文件 → 起一次子进程」。
    """
    if not watch_dir.is_dir():
        print(f"[watch] 目录不存在：{watch_dir}", file=sys.stderr)
        return 1
    print(f"[watch] 监视 {watch_dir}（每 {poll_s:.0f}s 扫一次，Ctrl+C 退出）")
    print(f"[watch] 透传参数：{' '.join(passthrough) if passthrough else '（无）'}")
    seen = {}          # path -> 上次采样的大小
    handled = set()    # 已提交过的路径（避免重复触发）
    rc_total = 0
    try:
        while True:
            try:
                current = {p for p in watch_dir.iterdir()
                           if p.is_file() and p.suffix.lower() in MEDIA_EXTS}
            except OSError as e:
                print(f"[watch] 扫描失败：{e}", file=sys.stderr)
                time.sleep(poll_s)
                continue
            for p in current - handled:
                try:
                    size = p.stat().st_size
                except OSError:
                    continue
                if size > 0 and seen.get(p) == size:
                    handled.add(p)
                    print(f"\n[watch] 发现稳定素材 {p.name}（{size/1024/1024:.1f} MB）")
                    cmd = [sys.executable, str(Path(__file__).resolve()), str(p)] + passthrough
                    rc = subprocess.call(cmd)
                    rc_total = rc_total or rc
                    if rc != 0:
                        print(f"[watch] {p.name} 处理失败（rc={rc}），继续监视", file=sys.stderr)
                else:
                    seen[p] = size
            # 清掉已消失文件的采样记录，避免长期运行时字典无限增长
            seen = {k: v for k, v in seen.items() if k in current}
            time.sleep(poll_s)
    except KeyboardInterrupt:
        print(f"\n[watch] 已停止，本次共处理 {len(handled)} 个素材")
        return rc_total


def main():
    try:
        return _main()
    finally:
        # 包括批处理中断、清单生成异常等提前离开主流程的路径。
        shutdown_asr_worker()


def _main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    # stderr 同样锁 UTF-8：提示类信息（说话人、显存、排版失败）此前走 GBK，
    # 在 UTF-8 控制台下会显示成乱码
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="音视频全自动批量（拆轨 + 人声分离 + 说话人分离转写 → 转写文稿 / 结构化总结）")
    ap.add_argument("input", nargs="?", help="视频/音频文件或包含它们的文件夹（--watch 时可省略）")
    ap.add_argument("--also-file", type=Path, action="append", default=[], metavar="FILE",
                    help="与首个文件共用一次 Word 交付进程，可重复指定，仅处理明确选中的文件")
    ap.add_argument("--watch", metavar="DIR", default=None,
                    help="目录监视模式：持续扫 DIR，发现新素材（大小稳定后）自动跑完整管线；"
                         "本进程只做投递，实际转写起子进程。幂等由管线自身的完成判定与缓存键保证")
    ap.add_argument("-o", "--output", help="输出目录（默认 <输入>/separated_out）")
    ap.add_argument("--require-gpu", action="store_true",
                    default=os.environ.get("AV2M_REQUIRE_GPU") == "1",
                    help="先实测 CUDA，失败立即停止，禁止自动回落 CPU")
    ap.add_argument("--auto-separate", action="store_true",
                    help="仅对估计信噪比至少 35 dB 的纯音频跳过 Demucs，不确定时保留分离")
    ap.add_argument("--force", action="store_true", help="已处理过的也重跑")
    ap.add_argument("--no-asr", action="store_true", help="只拆轨+人声分离，不转写不生成文稿")
    ap.add_argument("--no-separate", action="store_true",
                    help="跳过人声/背景音分离（纯人声音频适用，直接进转写）")
    ap.add_argument("--demucs-model", default="htdemucs",
                    choices=["htdemucs", "htdemucs_ft", "mdx_extra", "mdx_extra_q",
                             "hdemucs_mmi", "htdemucs_6s"],
                    help="人声分离模型：htdemucs 默认；htdemucs_ft 是官方微调版，质量更好但慢约 4 倍；"
                         "mdx_extra 更强但可能引入伪影。换模型会按新模型重跑分离")
    ap.add_argument("--meeting", action="store_true",
                    help="产出会议原文（带时间戳；默认产出转写文稿。转写恒带说话人分离）")
    ap.add_argument("--reconcile-overlap", action="store_true",
                    help="试验性中文抢话校对，需本地引擎、GPU、--meeting 和 pyannote")
    ap.add_argument("--raw-transcript", action="store_true",
                    help="会议原文保留逐句粒度（不合并发言块、不过滤语气词与外语幻觉）。"
                         "默认会把同一人连续发言合并成块、内联极短插话、丢弃纯语气块，"
                         "版面可读性显著更好；需要逐句回查原始识别结果时加本参数")
    ap.add_argument("--no-diarize", action="store_true",
                    help="单人素材跳过说话人分离，与 --meeting 互斥")
    ap.add_argument("--diarize-engine", choices=["campp", "pyannote", "auto"], default="auto",
                    help="本地说话人分离引擎（Understanding 和 Filetrans 由云端分人）："
                         "auto=会议自动用 pyannote（重叠语音更准），其余用 campp；"
                         "campp=轻量声纹聚类；pyannote=分割模型（需已装）")
    ap.add_argument("--num-speakers", type=int, default=None,
                    help="已知说话人数（pyannote 引擎）：精确人数最准，如两人对谈就填 2")
    ap.add_argument("--min-speakers", type=int, default=None,
                    help="说话人数下限（pyannote 引擎），配合 --max-speakers 挡住过度切分")
    ap.add_argument("--max-speakers", type=int, default=None,
                    help="说话人数上限（pyannote 引擎）；人数不确定时用它，比让模型自由推断稳")
    ap.add_argument("--pyannote-chunk-s", type=int, default=None,
                    help="pyannote 单块时长上限秒（默认 900，0=不分块）：长素材分块显著降内存峰值")
    ap.add_argument("--pyannote-overlap-s", type=int, default=None,
                    help="pyannote 块间重叠秒（默认 30）：供跨块说话人标签映射，太小会多认出说话人")
    ap.add_argument("--align-engine", choices=["auto", "fa-zh", "native"], default="auto",
                    help="字幕对齐后端：auto=有 Qwen3-ForcedAligner 就用、否则 fa-zh（默认）；"
                         "fa-zh=中文专用；native=多语言（需先下载 Qwen3-ForcedAligner-0.6B）")
    ap.add_argument("--itn-backend", choices=["auto", "wtp", "legacy"], default="auto",
                    help="ITN 后端：auto=装了 WeTextProcessing 就用、否则自写规则（默认）；"
                         "wtp=强制 WeTextProcessing；legacy=自写零依赖规则")
    ap.add_argument("--threshold", type=float, default=None,
                    help="声纹聚类阈值（仅 campp 引擎，默认 0.75）：单人素材被误切成多人时调低试 0.6~0.65；"
                         "配合 --force 生效，不同配置存独立缓存")
    ap.add_argument("--hotwords", default=None,
                    help="热词/上下文（逗号分隔），偏置识别引擎提升专名准确率，如 "
                         "'胚布,白配检测,库龄机制'；未指定时自动加载根目录 hotwords.txt（每行一个词）；"
                         "变更热词后自动用新缓存重转")
    ap.add_argument("--names", default=None,
                    help="说话人改名（如 '0=赵总,1=张会计'）——会议原文的说话人标签将显示真实姓名")
    ap.add_argument("--srt", action="store_true",
                    help="额外产出 .srt 字幕（Understanding 使用句级时间戳）")
    ap.add_argument("--vtt", action="store_true",
                    help="额外产出 .vtt 字幕（WebVTT，HTML5 video 的 track 与视频平台直接可用）；"
                         "与 --srt 共用一次对齐，可同时开")
    ap.add_argument("--rttm", action="store_true",
                    help="额外产出 .rttm 说话人日志（RTTM 标准格式：pyannote.metrics / meeteval / "
                         "dscore 可直接读，外部复核分离结果不用再写转换脚本）")
    ap.add_argument("--min-dur", type=int, default=None,
                    help="字幕最短显示时长 ms（默认 700；语速快时避免一闪而过，0=不补）")
    ap.add_argument("--max-cps", type=float, default=None,
                    help="字幕最大阅读速度 字/秒（默认 12；超出按字数拉长显示，0=只按最小时长兜底）")
    ap.add_argument("--asr-engine", choices=["qwen", "aed", "auto", "cloud"],
                    default=env_default("ASR_ENGINE", ("qwen", "aed", "auto", "cloud"), "qwen"),
                    help="识别引擎：qwen=Qwen3-ASR-1.7B（默认，多语言）；aed=FireRedASR2-AED（中/英/粤更准）；"
                         "auto=按 --language 路由（中/英/粤走 aed，其余走 qwen）；"
                         "cloud=阿里云百炼（需 DASHSCOPE_API_KEY，默认 qwen-audio-3.1-asr-flash-filetrans）；"
                         "可用环境变量 ASR_ENGINE 改本机默认值")
    ap.add_argument("--cloud-model", choices=CLOUD_MODEL_CHOICES,
                    help="云端默认和 auto 均用 Filetrans，本地音频自动经 OSS 临时上传。"
                         "可手动选择 understanding 或 omni，失败不会自动切换模型")
    ap.add_argument("--cloud-url", help="Filetrans 已有的 HTTP(S) 音频链接，仅用于单文件")
    ap.add_argument("--itn", action="store_true",
                    help="中文逆文本正则化：三百二十万元->320万元、百分之八十->80%%，"
                         "二零二六年十月十五日->2026年10月15日（自写规则，零依赖）")
    ap.add_argument("--split-channels", action="store_true",
                    help="按声道分轨转写：双人分声道录制（电话/双麦）把左右声道当两个说话人，"
                         "输出带说话人标签的文稿；会自动跳过 Demucs 与声纹聚类，非立体声回退普通模式")
    ap.add_argument("--emotion", action="store_true",
                    help="emotion2vec 整段情绪分析（8 类情绪写入结果 json 的 emotions 字段；不做笑声/掌声事件检测）")
    ap.add_argument("--speaker-db", nargs="?", const="auto", default=None,
                    help="声纹库：跨文件复用说话人身份（campp 与 pyannote 两条路径都支持）。裸写或 "
                         "auto=输出目录 speaker_db.json（有则复用无则建库、命中自动更新）；也可给显式 JSON 路径")
    ap.add_argument("--replace", default=None,
                    help="专名/错词确定性纠错（如 '小蜜=>小米,开饭时间=>开放时间'）——"
                         "比 --hotwords 的 prompt 偏置可靠；变更后可用原始识别缓存重出稿")
    ap.add_argument("--denoise", action="store_true",
                    help="转写前跑 ZipEnhancer 降噪（仅真实含 BGM/强噪素材；干净素材不加更好）")
    ap.add_argument("--vad", choices=["auto", "fsmn", "firered"], default="auto",
                    help="VAD 切段后端：auto=按用途自动选（分离链路 fsmn、--no-diarize 长音频 firered，"
                         "装了 FireRedVAD 才换）；fsmn=FunASR 内置；firered=FireRedVAD（误报更低）")
    ap.add_argument("--language", default=None,
                    help="强制语言（zh/en/yue/ja 等代码），默认自动检测")
    ap.add_argument("--dialect", default=None, metavar="NAME",
                    help="声明方言（如 四川/河南/粤语）：配合 --asr-engine auto 时走 qwen 而非 AED。"
                         # argparse 会对 help 做 % 格式化，字面百分号须写成 %%
                         "AED 的方言精度明显低于普通话（CER 2.89%% vs 方言集均值 11.55%%）")
    ap.add_argument("--max-line", type=int, default=None,
                    help="单条字幕最大字数（至少 8，默认 28，配合 --srt / --vtt 使用）")
    ap.add_argument("--merge-gap", type=int, default=None,
                    help="相邻同说话人合并间隔 ms（默认 800，0 关闭）")
    ap.add_argument("--asr-extra", default=None,
                    help="其余 qwen_asr 参数原样透传（如 '--fuzzy --min-seg 300'）；"
                         "变更后自动用新缓存重转")
    ap.add_argument("--low-conf-mark", type=float, default=0.6,
                    help="会议原文里置信度低于此值(0-1)的段落行尾加【待校对】标记（默认 0.6；"
                         "置信度仅 AED/Qwen 引擎产出，云端与旧缓存缺字段不标记）。"
                         "只改渲染不进缓存键，改阈值无需重转")
    ap.add_argument("--no-conf-mark", action="store_true",
                    help="不在会议原文里标记低置信度段落")
    ap.add_argument("--verbose", action="store_true",
                    help="实时透传各子进程输出（排查卡顿与失败原因时用）")
    ap.add_argument("--clean", action="store_true",
                    help="完成后删除中间件（人声/背景音/转写用 wav 与转写缓存 json），"
                         "只留成稿 md/docx/srt；拆轨产物保留")
    ap.add_argument("--cache-max-age", type=float, default=None, metavar="DAYS",
                    help="启动时先清理输出目录里超过 N 天的中间件（缓存与分离音频）；"
                         "只影响重跑成本，不影响正确性。成稿永不删")
    ap.add_argument("--cache-max-size", default=None, metavar="SIZE",
                    help="启动时把中间件总量压到 SIZE 以内（如 20G），最旧优先；"
                         "与 --cache-max-age 可同时用，取并集")
    ap.add_argument("--prune-cache", action="store_true",
                    help="只清缓存不转写：按 --cache-max-age / --cache-max-size 清理后退出")
    ap.add_argument("--topic", default=None, metavar="主题",
                    help="成稿命名主题：给出时产出「原文-<主题>-<日期>」/「纪要-<主题>-<日期>」，"
                         "日期取录音文件名里的 8 位录制日；不给则沿用「会议原文-<录音名>」。"
                         "纪要沿用同一主题命名，由会话内 AI 按此规则落盘")
    ap.add_argument("--flat", action="store_true",
                    help="成稿另存素材同目录，保留 md 与缓存。加 --clean 清理中间件")
    ap.add_argument("--docx-only", action="store_true",
                    help="只交付原文 Word，逐份清理本次工作目录，重名另存")
    companion = ap.add_mutually_exclusive_group()
    companion.add_argument("--companion-docx", type=Path,
                           help="与 --docx-only 合用，原样交付 Agent 排好版的总结稿或纪要 Word")
    companion.add_argument("--companion-md", type=Path,
                           help="与 --docx-only 合用，将 Agent 编排的总结稿或纪要 Markdown 转为 Word")
    ap.add_argument("--log", action="store_true",
                    help="把本次运行输出追加写入 <输出目录>/run.log，便于批量跑完回溯")
    ap.add_argument("--replace-file", nargs="?", const="auto", default=None,
                    help="纠错词典文件（每行 '错=>对'）；未指定时自动加载根目录 replace_dict.txt（存在即加载）；"
                         "裸写或 auto=根目录 replace_dict.txt")
    ap.add_argument("--replace-save", nargs="?", const="auto", default=None,
                    help="把本次纠错条目合并写回词典（裸写或 auto=根目录 replace_dict.txt，键同新值覆盖）")
    ap.add_argument("--include-transcript", action="store_true",
                    help="在 --json 单文件响应中附带本次出稿的逐段文本，默认关闭")
    ap.add_argument("--json", action="store_true", dest="json_out",
                    help="把运行结果打成单个 JSON 对象输出到 stdout（供 agent / 脚本消费）；"
                         "进度与日志仍走 stderr，人类可读输出默认不变。"
                         "退出码固定：0 成功 / 1 有素材失败 / 2 参数错误 / 20 输入不存在 / 30 参数冲突")
    # 这两项也支持主管线直接指定。旧调用 --asr-extra "--cloud-model=xxx"
    # 的值会被 argparse 错当成另一个顶层选项，合成单个参数以保留原语义。
    argv = sys.argv[1:]
    for i in range(len(argv) - 2, -1, -1):
        if argv[i] == "--asr-extra" and argv[i + 1].startswith(("--cloud-model=", "--cloud-url=")):
            argv[i:i + 2] = ["--asr-extra=" + argv[i + 1]]
    args = ap.parse_args(argv)
    if args.docx_only and (args.no_asr or args.srt or args.vtt or args.rttm or args.flat
                           or args.log or args.prune_cache or args.cache_max_age is not None
                           or args.cache_max_size):
        emit_error(args.json_out, EXIT_CONFLICT, "--docx-only 不能与跳过转写、字幕、RTTM、平铺、日志或缓存淘汰合用")
        return EXIT_CONFLICT
    extra_draft = args.companion_docx or args.companion_md
    if args.also_file and (not args.docx_only or not args.input or args.watch or extra_draft
                           or args.include_transcript or Path(args.input).is_dir()):
        emit_error(args.json_out, EXIT_CONFLICT, "--also-file 仅用于多文件 --docx-only，不支持附稿或单份原文响应")
        return EXIT_CONFLICT
    if extra_draft:
        if not args.docx_only or not args.input or args.watch or not Path(args.input).is_file():
            emit_error(args.json_out, EXIT_CONFLICT, "附稿需要 --docx-only 和单个素材文件")
            return EXIT_CONFLICT
        suffix = ".docx" if args.companion_docx else ".md"
        if extra_draft.suffix.lower() != suffix or not extra_draft.is_file():
            emit_error(args.json_out, EXIT_USAGE, f"请指定有效的 {suffix} 附稿文件")
            return EXIT_USAGE
    if args.max_line is not None and args.max_line < 8:
        emit_error(args.json_out, EXIT_USAGE, "--max-line 至少为 8，避免短句硬切失效")
        return EXIT_USAGE
    if args.auto_separate and args.no_separate:
        emit_error(args.json_out, EXIT_CONFLICT, "--auto-separate 与 --no-separate 互斥")
        return EXIT_CONFLICT
    if args.meeting and args.no_diarize:
        emit_error(args.json_out, EXIT_CONFLICT,
                   "--meeting 需要说话人分离产出说话人标签，不能与 --no-diarize 同用")
        return EXIT_CONFLICT

    if args.include_transcript and (not args.json_out or args.watch or args.no_asr
                                    or args.prune_cache or not args.input or not Path(args.input).is_file()):
        emit_error(args.json_out, EXIT_USAGE, "--include-transcript 需要 --json 和单文件转写")
        return EXIT_USAGE
    # 监听、清缓存和查找历史任务前先校验，已移除的参数不能静默命中旧稿。
    custom_extra = split_asr_extra(args.asr_extra) if args.asr_extra else []
    if args.cloud_model is not None:
        custom_extra += ["--cloud-model", args.cloud_model]
    if args.cloud_url is not None:
        custom_extra += ["--cloud-url", args.cloud_url]
    try:
        custom_extra, cloud_model = resolve_asr_extra(args.asr_engine, custom_extra)
    except argparse.ArgumentError as exc:
        emit_error(args.json_out, EXIT_USAGE, f"转写参数有误：{exc}")
        return EXIT_USAGE
    if "--cloud-url" in custom_extra and (args.watch or args.also_file or args.split_channels
                                          or not args.input or Path(args.input).is_dir()):
        emit_error(args.json_out, EXIT_CONFLICT, "--cloud-url 只适用于单文件且不能分声道")
        return EXIT_CONFLICT
    if args.watch:
        # 监视模式下本进程只做投递：把本次除 input/--watch 外的全部参数原样透传给
        # 子进程，语义与用户手工跑一次完全一致，不复制任何管线逻辑。
        passthrough, skip_next = [], False
        argv = sys.argv[1:]
        for i, tok in enumerate(argv):
            if skip_next:
                skip_next = False
                continue
            if tok == "--watch":
                skip_next = True
                continue
            if tok.startswith("--watch="):
                continue
            # --json 是本次调用的输出契约，不该透传给每个子进程——
            # 否则子进程各自往 stdout 打 JSON，watch 主进程的输出就乱了。
            if tok == "--json":
                continue
            if not tok.startswith("-") and Path(tok) == Path(args.watch):
                continue   # 位置参数（若用户同时给了 input 且等于 watch 目录）
            passthrough.append(tok)
        return watch_dir(Path(args.watch), passthrough)

    # --prune-cache 是纯维护动作：只清缓存不转写，不要求给素材，用 -o 指定输出目录。
    if getattr(args, "prune_cache", False):
        if args.cache_max_age is None and not args.cache_max_size:
            ap.error("--prune-cache 需要同时给 --cache-max-age 或 --cache-max-size")
        target = Path(args.output) if args.output else (
            Path(args.input).parent / "separated_out" if args.input else None)
        if target is None:
            ap.error("--prune-cache 需要 -o <输出目录> 或一个素材路径用于推断输出目录")
        return prune_cache_dir(target, args.cache_max_age, args.cache_max_size)

    if not args.input:
        ap.error("缺少输入：请给出文件/文件夹，或用 --watch DIR 进入监视模式")
    src = Path(args.input)
    if not src.exists() and not args.also_file:
        emit_error(args.json_out, EXIT_INPUT_MISSING, f"输入不存在：{src}")
        return EXIT_INPUT_MISSING
    out_dir = Path(args.output) if args.output else (
        src.parent / "separated_out" if src.is_file() or args.also_file else src / "separated_out")

    # 缓存淘汰放在最前：先腾出空间再干活，避免长素材跑到一半才发现盘满。
    if args.cache_max_age is not None or args.cache_max_size:
        prune_cache_dir(out_dir, args.cache_max_age, args.cache_max_size)

    if args.also_file:
        medias = list(dict.fromkeys(p.resolve() for p in [src, *args.also_file]))
    elif src.is_file():
        if src.suffix.lower() not in MEDIA_EXTS:
            emit_error(args.json_out, EXIT_USAGE, f"不支持的文件类型：{src.suffix}")
            return EXIT_USAGE
        medias = [src]
    else:
        # 排除输出目录：默认输出就落在输入目录下的 separated_out，其拆轨产物
        # （完整音轨.m4a / 无声视频.mp4）与分离中间件同样是 MEDIA_EXTS，不排除的话
        # 第二次运行会把它们当新素材再跑一遍 Demucs，既白烧算力又互相覆盖同名 stem
        try:
            out_abs = out_dir.resolve()
        except OSError:
            out_abs = out_dir
        medias = sorted(
            p for p in src.rglob("*")
            if p.is_file() and p.suffix.lower() in MEDIA_EXTS and not _is_under(p, out_abs)
            and not (p.parent / ".av-source.json").is_file())
    if not medias:
        emit_error(args.json_out, EXIT_INPUT_MISSING, "没找到视频/音频文件")
        return EXIT_INPUT_MISSING

    # 只有需要本地分离的会议才探测 pyannote，缺失时回落 campp。
    if args.diarize_engine == "auto":
        if cloud_model in ("understanding", "filetrans"):
            diarize_engine = None
        elif args.meeting and pyannote_available():
            diarize_engine = "pyannote"
        elif args.meeting:
            diarize_engine = "campp"
            print("[提示] 未安装 pyannote.audio，说话人分离回落到 campp 声纹聚类；"
                  "抢话严重的会议可装 pyannote 后获得更准的分割", file=sys.stderr)
        else:
            diarize_engine = None
    else:
        diarize_engine = args.diarize_engine
    if args.reconcile_overlap:
        if (not args.meeting or args.asr_engine == "cloud" or diarize_engine != "pyannote"
                or args.split_channels or args.no_asr):
            emit_error(args.json_out, EXIT_CONFLICT,
                       "--reconcile-overlap 需要 --meeting、本地识别和 pyannote，不支持分声道")
            return EXIT_CONFLICT
        args.require_gpu = True
    # auto 持久化文件：声纹库仍放输出目录（跨素材共享）；纠错词典与热词表改放管线根目录固定位置
    # 项目级词表跨素材复用。
    speaker_db_arg = str(out_dir / "speaker_db.json") if args.speaker_db == "auto" else args.speaker_db
    default_dict = SCRIPT_DIR / "replace_dict.txt"
    if args.replace_file is None:
        # 未显式指定时：固定词典存在则自动加载（无需每次带参数）
        replace_file_arg = str(default_dict) if default_dict.is_file() else None
    elif args.replace_file == "auto":
        replace_file_arg = str(default_dict) if default_dict.is_file() else None
    else:
        replace_file_arg = args.replace_file
    replace_save_arg = str(default_dict) if args.replace_save == "auto" else args.replace_save
    # 热词表：未显式给出时读固定位置 hotwords.txt（每行一个词，# 注释）
    if args.hotwords is None:
        hot_file = SCRIPT_DIR / "hotwords.txt"
        if hot_file.is_file():
            words = [ln.strip() for ln in hot_file.read_text(encoding="utf-8").splitlines()
                     if ln.strip() and not ln.startswith("#")]
            if words:
                args.hotwords = ",".join(words)
    # 引擎内纠错需要单独的识别缓存，普通替换只影响成稿。
    dict_hash = None
    if replace_file_arg:
        try:
            dict_hash = hashlib.sha256(Path(replace_file_arg).read_bytes()).hexdigest()[:8]
        except OSError:
            dict_hash = None
    # 普通确定性替换留在出稿层，--fuzzy / 写回词典保留引擎原有行为。
    rules = []
    if not args.replace_save and (not args.asr_extra or custom_extra == ["--cloud-model", cloud_model]):
        try:
            rules = state.corrections(replace_file_arg, args.replace)
        except (OSError, UnicodeError) as exc:
            emit_error(args.json_out, EXIT_USAGE, f"无法读取纠错词典 {exc}")
            return EXIT_USAGE
        args.replace = replace_file_arg = dict_hash = None
    # 额外 ASR 参数：显式项 + --asr-extra 合并，统一进命令行与缓存键
    # VAD 后端先在这里解析成确定名字：子进程的 auto 会按它自己的 --diarize 判断，
    # 而管线这里还知道 no_diarize，两处判断口径必须统一在管线这一侧，否则
    # "子进程实际用 firered、缓存键却记 auto"会让换后端后继续复用旧结果。
    vad_arg = resolve_vad_arg(args.vad, diarize=not args.no_diarize)
    extra = []
    for flag, val in (("--replace", args.replace), ("--replace-file", replace_file_arg),
                      ("--replace-save", replace_save_arg),
                      ("--language", args.language), ("--dialect", args.dialect),
                      ("--speaker-db", speaker_db_arg),
                      ("--max-line", args.max_line), ("--merge-gap", args.merge_gap),
                      ("--min-dur", args.min_dur), ("--max-cps", args.max_cps),
                      ("--vad", vad_arg),
                      # 说话人数只影响分离结果，必须进缓存键（不同人数=不同 lines）
                      ("--num-speakers", args.num_speakers),
                      ("--min-speakers", args.min_speakers),
                      ("--max-speakers", args.max_speakers),
                      ("--pyannote-chunk-s", args.pyannote_chunk_s),
                      ("--pyannote-overlap-s", args.pyannote_overlap_s)):
        if val is not None:
            extra += [flag, str(val)]
    if args.speaker_db == "auto":
        extra.append("--speaker-db-save")   # auto=有库复用无库建库，命中/新增都更新库
    if args.denoise:
        extra.append("--denoise")
    if args.itn:
        extra.append("--itn")
        if args.itn_backend and args.itn_backend != "auto":
            extra += ["--itn-backend", args.itn_backend]
    if args.emotion:
        extra.append("--emotion")
    if args.reconcile_overlap:
        extra.append("--reconcile-overlap")
    if args.align_engine and args.align_engine != "auto":
        # 对齐后端只影响字幕，不进缓存键（否则换后端要重转），但补字幕通道要用
        extra += ["--align-engine", args.align_engine]
    extra += custom_extra
    for bad in RESERVED_ASR_ARGS:
        if bad in extra:
            emit_error(args.json_out, EXIT_USAGE,
                       f"--asr-extra 不允许传入管线保留参数：{bad}")
            return EXIT_USAGE
    gpu = {}
    if args.require_gpu:
        if any(t.split("=")[0] == "--device" for t in extra):
            emit_error(args.json_out, EXIT_CONFLICT, "--require-gpu 不允许额外指定设备")
            return EXIT_CONFLICT
        try:
            gpu = state.require_cuda()
        except RuntimeError as exc:
            emit_error(args.json_out, EXIT_FAILED, str(exc))
            return EXIT_FAILED
        os.environ["AV2M_REQUIRE_GPU"] = "1"
        print(f"[GPU] {gpu['gpu']} | {gpu['torch']} | cuda:0", file=sys.stderr)
    opts = {"auto_separate": args.auto_separate, "corrections": rules, "require_gpu": args.require_gpu,
            "docx_only": args.docx_only,
            "min_dur": args.min_dur, "max_cps": args.max_cps,
            "threshold": args.threshold, "diarize_engine": diarize_engine,
            "hotwords": args.hotwords, "names": args.names, "srt": args.srt, "vtt": args.vtt,
            "engine": args.asr_engine if args.asr_engine != "qwen" else None,
            "extra": extra, "verbose": args.verbose, "clean": args.clean,
            "flat": args.flat, "dict_hash": dict_hash,
            # 成稿命名主题：只影响文件名，不进缓存键（改名不该触发重转）
            "topic": args.topic,
            "demucs_model": args.demucs_model, "split_channels": args.split_channels,
            "no_diarize": args.no_diarize,
            # rttm 只由主管线写（不进 ASR 子进程：它的产物会在工作目录里重复一份）
            "rttm": args.rttm,
            # 供 _align_srt_only 补字幕时透传（不进缓存键）
            "align_engine": args.align_engine, "language": args.language,
            "max_line": args.max_line,
            # 低置信度标记阈值：纯渲染层参数，不进缓存键（改阈值不该触发重转）
            "low_conf_mark": None if args.no_conf_mark else args.low_conf_mark,
            # 逐句粒度开关：同样是渲染层参数，命中缓存只重出稿，不重跑识别
            "raw_transcript": args.raw_transcript}

    # --json 模式：stdout 只允许出现最后那一个 JSON 对象，其余人类可读输出全部改道 stderr。
    # 不这么做的话 agent 拿到的 stdout 会混着进度行，管道给 jq 直接解析失败。
    json_stdout = sys.stdout if args.json_out else None
    if args.json_out:
        sys.stdout = sys.stderr

    # 日志落盘：终端与 run.log 双写，批量跑完还能回溯
    log_path = None
    log_handle = None
    if args.log:
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "run.log"
        log_handle = log_path.open("a", encoding="utf-8")
        sys.stdout = _Tee(sys.stdout, log_handle)
        sys.stderr = _Tee(sys.stderr, log_handle)
        print(f"\n===== 运行开始 {time.strftime('%Y-%m-%d %H:%M:%S')}，素材 {len(medias)} 个 =====")

    warn_low_vram()

    total = len(medias)
    run_t0 = time.time()
    ok = skip = fail = novoice = redocx = resrt = invalid = 0
    items = []
    transcript = None
    for idx, v in enumerate(medias, 1):
        item_t0 = time.time()
        print(f"\n[{idx}/{total}] {v.name}")
        status, detail = "failed", None
        work_root = out_dir
        runtime = {}
        delivered = []
        try:
            if args.also_file and (not v.is_file() or v.suffix.lower() not in MEDIA_EXTS):
                raise ValueError(f"找不到文件或不支持的素材类型：{v.name}")
            direct = args.no_separate or args.split_channels
            if args.auto_separate and not direct and v.suffix.lower() in AUDIO_EXTS:
                snr = estimate_snr_db(v)
                direct = snr is not None and snr >= 35
                print(f"[自动分离] {v.name} 信噪比 {snr} dB，{'跳过' if direct else '使用'} Demucs")
            mode = "split" if args.split_channels else "direct" if direct else args.demucs_model
            runtime["separation"] = mode
            job_opts = dict(opts, runtime=runtime, include_transcript=args.include_transcript)
            if args.docx_only:
                import docx_delivery

                def render(root):
                    work, _ = state.workspace(v, root, mode)
                    result = separate_one(v, work, args.force, meeting=args.meeting,
                                          opts=job_opts, no_separate=direct)
                    if result != "done":
                        raise RuntimeError(f"未产出会议原文（{result}）")
                    name = output_stem(v, args.meeting or args.split_channels, args.topic)
                    return work / v.stem / (name + ".docx")

                delivered = docx_delivery.deliver(out_dir, render, extra_draft)
                r = "done"
            else:
                work_root, _ = state.workspace(v, out_dir, mode)
                r = separate_one(v, work_root, args.force, do_asr=not args.no_asr,
                                 meeting=args.meeting, opts=job_opts, no_separate=direct)
            status = r
            if r == "skip":
                skip += 1
                print(f"[跳过] {v.name}（已处理过，--force 可重跑）")
            elif r == "novoice":
                novoice += 1
                print(f"[无人声] {v.name}（转写为空，仅出拆轨+分离件）")
            elif r == "redocx":
                redocx += 1
                print(f"[补排版] {v.name} → {work_root / v.stem}")
            elif r == "resrt":
                resrt += 1
                print(f"[补字幕] {v.name} → {work_root / v.stem}")
            else:
                ok += 1
                print(f"[完成] {v.name} → {', '.join(map(str, delivered)) if delivered else work_root / v.stem}")
        except AudioTrackMissing as e:
            # 素材本身没有音轨（或音频损坏）：不算处理失败，单独归类
            invalid += 1
            status = "no_audio_track"
            detail = str(e)
            print(f"[无音轨] {v.name}：{e}")
        except subprocess.CalledProcessError as e:
            fail += 1
            # 打印失败尾部 20 行：原先只留最后一行，真正原因往往在上面几行；
            # 输出已按 UTF-8 解码，不会因 GBK 错位丢成空
            detail = (e.stderr or e.stdout or "").strip()
            if detail:
                tail = "\n".join(detail.splitlines()[-20:])
                print(f"[失败] {v.name}：\n{tail}")
            else:
                print(f"[失败] {v.name}：{e}")
        except KeyboardInterrupt:
            print("\n用户中断")
            fail += 1
            break
        except Exception as e:
            # 兜底：缺 ffmpeg/demucs（FileNotFoundError）、缓存 JSON 损坏等不再中断整批
            fail += 1
            status = "failed"
            detail = f"{type(e).__name__}: {e}"
            print(f"[失败] {v.name}：{detail}")
        seconds = round(time.time() - item_t0, 1)
        print(f"    用时 {seconds} 秒（{idx}/{total}）")
        item = manifest_item(v, work_root, status, detail, seconds, topic=args.topic)
        if status in ("failed", "no_audio_track", "novoice") or args.no_asr:
            item["artifacts"] = []
        else:
            current = output_stem(v, args.meeting or args.split_channels, args.topic)
            wanted = {".md", ".docx"} | {"." + e for e in ("vtt", "srt", "rttm") if opts.get(e)}
            item["artifacts"] = [a for a in item["artifacts"] if Path(a).stem == current
                                 and Path(a).suffix in wanted]
            if args.flat:
                item["artifacts"] = [str(v.parent / Path(a).name) if Path(a).suffix != ".md"
                                     and (v.parent / Path(a).name).is_file() else a
                                     for a in item["artifacts"]]
        # 只交给显式请求的调用方，不把全文写进共享 manifest。
        transcript = runtime.pop("transcript", None)
        item["runtime"] = runtime
        item["work_dir"] = str(work_root / v.stem)
        if args.docx_only:
            item["artifacts"] = list(map(str, delivered))
            item["work_dir"] = str(out_dir)
            items.append(item)
            continue
        if args.meeting and status in ("done", "resrt", "redocx", "skip"):
            name = output_stem(v, True, args.topic)
            source = work_root / v.stem / (name + ".md")
            if source.is_file():
                found = _find_minutes(source.parent, v.parent, name)
                item["minutes"] = {"source": str(source), "skill": "meeting-notes-expert",
                                   "status": "found" if found else "awaiting_summary",
                                   "target": str(found or source.with_name(
                                       ("纪要-" if name.startswith("原文-") else "会议纪要-")
                                       + name.split("-", 1)[1] + ".md"))}
        items.append(item)

    elapsed = time.time() - run_t0
    print(f"\n汇总：完成 {ok} / 补排版 {redocx} / 补字幕 {resrt} / 无人声 {novoice} / 跳过 {skip} / 失败 {fail}"
          + (f" / 无音轨 {invalid}" if invalid else "")
          + f"，输出目录：{out_dir}")
    if total:
        print(f"耗时：总计 {elapsed:.1f} 秒，平均 {elapsed / total:.1f} 秒/个（{total} 个素材）")

    # 运行清单：把本次结果写成机器可读的一份记录，供后续索引、报表与 MCP 查询使用。
    # 写盘失败不影响已产出的成稿，只提示一行。
    manifest = None
    try:
        manifest = {
            "schema_version": 1,
            "gpu_check": gpu,
            "run_started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(run_t0)),
            "duration_seconds": round(elapsed, 1),
            "output_dir": str(out_dir),
            "summary": {"completed": ok, "redocx": redocx, "resrt": resrt, "novoice": novoice,
                        "skipped": skip, "failed": fail, "no_audio_track": invalid},
            "options": {k: opts.get(k) for k in ("engine", "diarize_engine", "require_gpu",
                                                 "auto_separate", "demucs_model", "no_diarize")
                        if opts.get(k) not in (None, False)},
            "items": items,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest["options"]["engine"] = args.asr_engine
        if cloud_model is not None:
            manifest["options"]["cloud_model"] = cloud_model
        if not args.docx_only:
            _write_json(out_dir / "manifest.json", manifest)
            print(f"[清单] 已写入 {out_dir / 'manifest.json'}")
    except OSError as e:
        print(f"[提示] 运行清单写入失败（不影响成稿）：{e}", file=sys.stderr)

    if log_handle is not None:
        print(f"===== 运行结束 {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
        # 先恢复原始流再关闭文件，避免 close 后仍有输出落在已关闭的句柄上
        sys.stdout = sys.stdout.streams[0]
        sys.stderr = sys.stderr.streams[0]
        log_handle.close()
        print(f"[日志] 已写入 {log_path}")
    # 退出码反映是否有素材失败：批量里个别失败仍会产出其余成稿（不该整批算崩），
    # 但调用方（脚本 / CI / --watch 子进程）必须能靠退出码区分「全成功」与「有失败」。
    # 部分成功的语义是「产出了部分结果但未全成」，统一按 1 返回。
    rc = EXIT_FAILED if (fail or invalid) else EXIT_OK

    # --json：把本次运行结果作为单个 JSON 对象打到 stdout，供 agent / 脚本直接消费。
    # 与 manifest.json 内容同源（同一个 dict），不另算一套，避免两处口径漂移。
    if args.json_out:
        payload = dict(manifest) if manifest else {
            "schema_version": 1, "duration_seconds": round(elapsed, 1),
            "output_dir": str(out_dir),
            "summary": {"completed": ok, "redocx": redocx, "resrt": resrt,
                        "novoice": novoice, "skipped": skip, "failed": fail,
                        "no_audio_track": invalid},
            "items": items,
        }
        payload["exit_code"] = rc
        if args.include_transcript and rc == EXIT_OK:
            payload["transcript"] = transcript
        payload["success"] = rc == EXIT_OK
        if rc != EXIT_OK:
            payload["suggestion"] = ERROR_HINTS.get(EXIT_FAILED, "")
        # 写到被改道之前的原始 stdout；此时 sys.stdout 可能仍指向 stderr 或 _Tee
        print(json.dumps(payload, ensure_ascii=False),
              file=json_stdout or sys.stdout, flush=True)

    return rc


if __name__ == "__main__":
    sys.exit(main())
