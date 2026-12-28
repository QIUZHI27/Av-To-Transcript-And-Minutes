#!/usr/bin/env python3
"""mcp_server.py — 把转写管线暴露成 MCP 工具，供 ZCode / Claude / Cursor 等客户端调用。

为什么要有它：现在让 agent 用这条管线，靠的是 SKILL.md 里写十几条命令行示例，
参数一多必然漂移（用错引擎、漏了 --rttm、把 --no-diarize 和 --meeting 混用）。
MCP 把参数校验、任务状态、结果分页收敛到工具契约里，agent 不需要记住命令行。

工具面（job 语义，参照 agentctl 的那套 start/status/result/cancel）：
    transcribe_start(path, options) -> job_id      提交任务，立即返回
    transcribe_status(job_id)      -> 状态与进度    queued/running/completed/failed
    transcribe_result(job_id, offset, limit)       分页取逐段转写
    transcribe_cancel(job_id)                      取消并保留已落盘分块
    transcribe_list()                              最近任务
    search_meetings(query, speaker, since, limit)  跨会议检索（FTS5）
    render_timeline(job_id)                        说话人泳道图 HTML 片段

关键约定（照抄 talkthrough-mcp 的成熟做法）：
- 幂等：按源路径、文件指纹、词表与参数去重，重复提交同一文件秒回已有 job。
- 长任务不在工具调用里阻塞：start 立即返回 job_id，管线在子进程里跑。
- 状态来自磁盘上的 job.json，进程重启后仍可查询。

跑法（stdio，MCP 客户端拉起）：
    python tools/mcp_server.py

依赖：uv sync --extra mcp（包含 mcp 与 filelock）
"""
import asyncio
import hashlib
import json
import os
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

if __package__:
    from . import run_state as state, transcript_pages
else:
    import run_state as state
    import transcript_pages

# pydantic 只在起 MCP server 与用 TranscribeOptions 时才需要。本模块的纯函数
# （build_cmd / job_key / 参数映射 / 命令行拼装）必须能在零依赖环境导入——
# CI 的 offline job 只装 numpy，顶层硬导入会让 131 项单测整体崩在 import 阶段。
# 缺依赖时用具名错误代替 ImportError，让调用方能给出可读结论。
try:
    from pydantic import BaseModel, ConfigDict, Field, model_validator
    _PYDANTIC_OK = True
except ImportError:                                    # pragma: no cover
    _PYDANTIC_OK = False
    BaseModel = ConfigDict = Field = model_validator = None


def require_pydantic():
    """用到模型前调一次；缺 pydantic 时给出安装指引而不是 NameError。"""
    if not _PYDANTIC_OK:
        raise SystemExit(
            "TranscribeOptions 需要 pydantic（它是 mcp SDK 的依赖）："
            "pip install mcp  或  uv sync --extra mcp")

ROOT = Path(__file__).resolve().parent.parent
PIPELINE = ROOT / "av_to_transcript_and_minutes.py"
JOBS_DIR = Path(os.environ.get("AV2M_JOBS") or (Path.home() / ".av2m" / "jobs"))

# 长轮询单次等待上限（秒）。取 25 而不是常见的 60：MCP 客户端的工具调用超时
# 普遍在 30 秒档（ZCode 实测 30 秒即掐断），等满 60 秒会被客户端先杀掉，
# 调用方拿到的是 timeout 错误而不是「还没完成，请继续轮询」这个有用信息。
# 需要更长的等待就多次调用，每次都在客户端超时线以内。
WAIT_SECONDS_MAX = 25


if _PYDANTIC_OK:
    class TranscribeOptions(BaseModel):
        """转写选项。单一事实源——schema、校验与命令行拼装都从这里出，
        不再维护「白名单集合 + bool 映射表 + 值映射表」三张需要人工保持一致的表。

        对外暴露成有类型的字段后，agent 从 inputSchema 就能看到每个参数的类型与合法取值，
        拼错在 schema 校验阶段即失败，不必等运行到 build_cmd 才报错。
        """

        model_config = ConfigDict(extra="forbid")   # 拼错的键直接拒，不静默忽略

        # —— 布尔开关 ——
        meeting: bool = Field(False, description="产出带时间戳与说话人标签的会议原文（默认产出转写文稿）")
        no_diarize: bool = Field(False, description="跳过说话人分离，单人素材更快；与 meeting 互斥")
        srt: bool = Field(False, description="额外产出 SRT 字幕文件")
        vtt: bool = Field(False, description="额外产出 WebVTT 字幕文件")
        rttm: bool = Field(False, description="额外产出标准 RTTM 说话人日志，供外部复核工具直读")
        itn: bool = Field(False, description="启用逆文本正则化，把「二零二六年」规整成 2026 年")
        emotion: bool = Field(False, description="标注每段语音的情绪")
        denoise: bool = Field(False, description="人声增强前处理，适用嘈杂或带背景音乐的素材")
        split_channels: bool = Field(False, description="按声道拆分后分别转写，适用双轨录音")
        reconcile_overlap: bool = Field(False, description="实验性中文会议抢话校对，需要 CUDA、pyannote 和本地识别")
        require_gpu: bool = Field(False, description="CUDA 实测失败时停止")
        auto_separate: bool = Field(False, description="按信噪比判断纯音频是否需要分离")
        no_separate: bool = Field(False, description="跳过人声/背景音分离，纯人声素材可省大量时间")

        # —— 带值参数 ——
        diarize_engine: Optional[Literal["campp", "pyannote", "auto"]] = Field(
            None, description="本地说话人分离引擎。auto=会议用 pyannote、其余用 campp")
        asr_engine: Optional[Literal["qwen", "aed", "auto", "cloud"]] = Field(
            None, description="识别引擎。qwen/aed 本地，cloud 默认百炼 Filetrans，auto 按语言路由")
        cloud_model: Optional[Literal["filetrans", "understanding", "omni", "auto"]] = Field(
            None, description="仅云端使用。默认和 auto 经 OSS 调用 Filetrans，其他模型需手动指定")
        vad: Optional[Literal["auto", "fsmn", "firered"]] = Field(
            None, description="VAD 后端，auto 按素材自动选择")
        num_speakers: Optional[int] = Field(
            None, ge=1, description="已知说话人数，精确人数最准（仅 pyannote 引擎）")
        min_speakers: Optional[int] = Field(None, ge=1, description="说话人数下限（仅 pyannote 引擎）")
        max_speakers: Optional[int] = Field(None, ge=1, description="说话人数上限，不确定人数时用它更稳")
        language: Optional[str] = Field(None, description="指定语言，如 zh / en / ja；不填则自动识别")
        names: Optional[str] = Field(None, description="说话人改名，形如「1=张三,2=李四」")
        hotwords: Optional[str] = Field(None, description="热词/上下文，多个词用逗号分隔")
        replace: Optional[str] = Field(None, description="确定性替换，形如「错词=>对词」，可重复逗号分隔")
        speaker_db: Optional[str] = Field(
            None, description="声纹库路径，跨文件复用说话人身份；传 auto 用默认位置")
        output: Optional[str] = Field(None, description="输出目录；默认 <输入所在目录>/separated_out")

        def to_cli(self) -> dict:
            """转成 build_cmd 认的扁平 dict：只保留显式设置过的项（exclude_unset 保住
            「传 False 与不传」的区别——不传时用管线默认值，传 False 才显式关闭）。"""
            out = {}
            for name, val in self.model_dump(exclude_unset=True).items():
                if name in _BOOL_FLAGS:
                    if val:
                        out[name] = True
                elif val not in (None, "", False):
                    out[name] = val
            return out

        @model_validator(mode="after")
        def _check_mutual_exclusion(self):
            """互斥组合必须在提交时就拒。放到子进程里炸的话，transcribe_start 已经返回了
            job_id，agent 拿到的是 queued，要等轮询到 failed 才知道参数错了——
            而错误原因埋在 run.log 里。这与「参数错误应在 schema 校验阶段失败」的原则冲突。
            """
            if self.auto_separate and self.no_separate:
                raise ValueError("auto_separate 与 no_separate 互斥")
            if self.meeting and self.no_diarize:
                raise ValueError("meeting 与 no_diarize 互斥：--meeting 需要说话人分离产出说话人标签")
            if self.cloud_model and (self.asr_engine or os.getenv("ASR_ENGINE", "")).strip().lower() != "cloud":
                raise ValueError("cloud_model 需要 asr_engine=cloud")
            if self.reconcile_overlap and (not self.meeting or self.split_channels
                                           or self.diarize_engine == "campp" or self.asr_engine == "cloud"):
                raise ValueError("reconcile_overlap 仅支持本地会议、pyannote 和非分声道输入")
            lo, hi = self.min_speakers, self.max_speakers
            if lo and hi and lo > hi:
                raise ValueError(f"min_speakers({lo}) 不能大于 max_speakers({hi})")
            if self.num_speakers and (lo or hi):
                # 管线里 num_speakers 优先级更高，同时给会让 min/max 静默失效
                raise ValueError("num_speakers 与 min_speakers/max_speakers 不要同时给；"
                                 "已知人数用 num_speakers，不确定才用区间")
            return self


    # 布尔开关 → 命令行 flag；其余字段统一走 _VALUE_FLAGS
_BOOL_FLAGS = {
    "meeting": "--meeting", "no_diarize": "--no-diarize", "srt": "--srt",
    "vtt": "--vtt", "rttm": "--rttm", "itn": "--itn", "emotion": "--emotion",
    "denoise": "--denoise", "split_channels": "--split-channels",
    "no_separate": "--no-separate", "require_gpu": "--require-gpu",
    "auto_separate": "--auto-separate",
    "reconcile_overlap": "--reconcile-overlap",
}
_VALUE_FLAGS = {
    "diarize_engine": "--diarize-engine", "num_speakers": "--num-speakers",
    "min_speakers": "--min-speakers", "max_speakers": "--max-speakers",
    "asr_engine": "--asr-engine", "cloud_model": "--cloud-model", "language": "--language", "names": "--names",
    "hotwords": "--hotwords", "replace": "--replace", "speaker_db": "--speaker-db",
    "vad": "--vad", "output": "--output",
}
# 白名单 = 两张映射表的键。有 pydantic 时再断言它与模型字段完全一致，
# 保证「agent 能传的参数」与「能拼成命令行的参数」不会各自漂移。
_mapped = set(_BOOL_FLAGS) | set(_VALUE_FLAGS)
_ALLOWED_OPTIONS = set(_mapped)

# 字段必须全部有命令行映射，否则新增字段会被 to_cli 静默丢弃（agent 传了却不生效）。
# 在导入期就断，比在运行期排查「参数没起作用」便宜得多。
if _PYDANTIC_OK:
    assert set(TranscribeOptions.model_fields) == _mapped, (
        f"TranscribeOptions 字段与命令行映射表不一致："
        f"缺映射={sorted(set(TranscribeOptions.model_fields) - _mapped)}，"
        f"多余={sorted(_mapped - set(TranscribeOptions.model_fields))}")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def content_hash(path):
    """提交阶段只读首尾各 1 MiB，大文件中段变更依靠文件元数据识别。"""
    p = Path(path)
    with p.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        block = 1 << 20
        h = hashlib.sha256(stream.read(block))
        if stat.st_size > block:
            stream.seek(max(block, stat.st_size - block))
            h.update(stream.read(block))
    return state.digest([stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino,
                         h.hexdigest()])


def job_key(path, options):
    src = Path(path).resolve()
    words = [ROOT / "replace_dict.txt"]
    if not options.get("hotwords"):
        words.append(ROOT / "hotwords.txt")
    defaults = [state.file_hash(p) if p.is_file() else None for p in words]
    engine = options.get("asr_engine") or os.getenv("ASR_ENGINE")
    # 同一模型的默认、auto 和显式选择共享任务。非云端沿用原有键。
    model = None
    if (engine or "").strip().lower() == "cloud":
        options = dict(options)
        selected = options.pop("cloud_model", None)
        model = "filetrans" if selected in (None, "auto") else selected
    return state.digest([os.path.normcase(str(src)), content_hash(src), options, defaults,
                         engine, model])[:16]


def job_dir(job_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", job_id):
        raise ValueError("任务编号无效")
    folder = JOBS_DIR / job_id
    if folder.resolve().parent != JOBS_DIR.resolve() or folder.is_symlink():
        raise ValueError("任务目录无效")
    return folder


def job_file(job_id):
    return job_dir(job_id) / "job.json"


def read_job(job_id):
    data = state.read_state(job_file(job_id))
    return data if data.get("job_id") == job_id else None


def write_job(job_id, data):
    path = job_file(job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    state.write_json(path, data)


def build_cmd(src, options):
    """把工具参数翻译成管线命令行。只接受白名单键——拼错的键静默忽略比报错更危险，
    所以未知键直接拒。"""
    unknown = sorted(set(options) - _ALLOWED_OPTIONS)
    if unknown:
        raise ValueError(f"不认识的参数：{', '.join(unknown)}；可用：{', '.join(sorted(_ALLOWED_OPTIONS))}")
    cmd = [sys.executable, str(PIPELINE), str(src)]
    for k, flag in _BOOL_FLAGS.items():
        if options.get(k):
            cmd.append(flag)
    for k, flag in _VALUE_FLAGS.items():
        v = options.get(k)
        if v not in (None, "", False):
            cmd += [flag, str(v)]
    return cmd


_pending = queue.Queue(maxsize=100)
_worker = None
_TERMINAL = {"completed", "failed", "cancelled"}
SLOT_TIMEOUT = 86400
JOB_TIMEOUT = max(1, int(os.getenv("AV2M_JOB_TIMEOUT") or 86400))


def _lock(name, timeout=10):
    # 仅任务调度依赖 filelock，离线工具与 CLI 仍可单独导入。
    from filelock import FileLock
    return FileLock(str(JOBS_DIR / name), timeout=timeout, thread_local=False)


def _tail(path, size=65536):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - size))
            return "\n".join(stream.read(size).decode("utf-8", "replace").splitlines()[-25:])
    except OSError:
        return ""


def _stop(proc):
    """仅由持有子进程句柄的监控进程停止任务，绝不按历史 PID 终止进程。"""
    if proc.poll() is not None:
        return False
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=5, check=True)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
    except (OSError, subprocess.SubprocessError):
        if proc.poll() is None:
            if os.name == "nt":
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
    return True


def _capture(data, response):
    """仅接受本次子进程的单文件响应。共享目录中的 manifest 可能已被其他 CLI 覆盖。"""
    response.seek(0)
    report = json.load(response)
    item, = report["items"]
    if Path(item["source"]) != Path(data["source"]) or not isinstance(report.get("transcript"), dict):
        raise ValueError("管线没有返回当前素材的转写结果")
    folder = job_dir(data["job_id"])
    data["work_dir"] = item["work_dir"]
    data["artifacts"] = item["artifacts"]
    for name in item["artifacts"]:
        if Path(name).suffix == ".md":
            state.publish_flat(Path(name), folder / "transcript.md")
            break
    data["result_hash"], data["pages_hash"] = transcript_pages.save(folder, report["transcript"])
    data["artifact_hashes"] = {p: state.file_hash(Path(p)) for p in item["artifacts"]}


def _execute(data):
    jid = data["job_id"]
    folder = job_dir(jid)
    log_path = folder / "run.log"
    if job_key(data["source"], data["options"]) != jid:
        raise ValueError("排队期间素材或默认配置已变化，请重新提交")
    with tempfile.TemporaryFile(dir=folder) as response, log_path.open("ab") as log:
        with _lock(".state.lock"):
            current = read_job(jid)
            if not current or current.get("attempt") != data["attempt"] or current["status"] != "queued":
                return
            log.truncate(0)
            proc = subprocess.Popen(data["command"], stdout=response, stderr=log,
                                    stdin=subprocess.DEVNULL, cwd=ROOT, start_new_session=os.name != "nt",
                                    env=os.environ | {"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
            data.update(status="running", started_at=now(), pid=proc.pid)
            try:
                write_job(jid, data)
            except Exception:
                _stop(proc)
                raise
        deadline = time.monotonic() + JOB_TIMEOUT
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    if (read_job(jid) or {}).get("cancel_requested"):
                        data["killed"] = _stop(proc)
                        data.update(status="cancelled", cancelled_at=now())
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"转写超过 {JOB_TIMEOUT} 秒，已停止。可调整 AV2M_JOB_TIMEOUT")
        finally:
            if proc.poll() is None:
                _stop(proc)
        data["exit_code"] = proc.returncode
        if data["status"] == "cancelled":
            return
        if proc.returncode:
            data.update(status="failed", error=_tail(log_path) or _tail_response(response))
            return
        _capture(data, response)
        data["status"] = "completed"


def _tail_response(response):
    response.seek(0)
    return response.read(4096).decode("utf-8", "replace") or "管线退出，未返回错误信息"


def _finish(data):
    jid = data["job_id"]
    with _lock(".state.lock"):
        current = read_job(jid)
        if current and current.get("attempt") == data["attempt"] and current["status"] not in _TERMINAL:
            data["finished_at"] = now()
            data.pop("pid", None)
            trim_run_log(job_dir(jid) / "run.log", RUN_LOG_MAX_BYTES)
            write_job(jid, data)


def _queued(data):
    current = read_job(data["job_id"])
    return current and current.get("attempt") == data["attempt"] and current["status"] == "queued"


def _supervise(data):
    """独立进程持有执行锁和管线句柄。客户端退出后继续处理取消、超时和结果落盘。"""
    with _owner_lock(data["job_id"], data["attempt"], "watch"):
        try:
            slot = _lock(".runner.lock", timeout=1)
            until = time.monotonic() + SLOT_TIMEOUT
            while _queued(data):
                try:
                    slot.acquire()
                except TimeoutError:
                    if time.monotonic() >= until:
                        raise TimeoutError("等待转写执行锁超时")
                    continue
                try:
                    _execute(data)
                finally:
                    slot.release()
                break
        except Exception as exc:
            data.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        _finish(data)


def run_job(data):
    if not _queued(data):
        return
    # 通过匿名管道传递已校验命令，不从可编辑的历史 job.json 读取命令执行。
    request = json.dumps({"data": data, "root": str(ROOT.resolve()),
                          "timeout": JOB_TIMEOUT, "log_limit": RUN_LOG_MAX_BYTES},
                         ensure_ascii=False).encode()
    cmd = [sys.executable, str(Path(__file__).resolve().with_name("job_supervisor.py"))]
    try:
        proc = subprocess.run(cmd, input=request, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              cwd=Path(__file__).resolve().parent, start_new_session=os.name != "nt",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                              timeout=SLOT_TIMEOUT + JOB_TIMEOUT + 120,
                              env=os.environ | {"AV2M_JOBS": str(JOBS_DIR.resolve()),
                                                "PYTHONIOENCODING": "utf-8"})
        if proc.returncode:
            raise RuntimeError(proc.stderr[-4096:].decode("utf-8", "replace") or
                               f"任务监控异常退出，退出码 {proc.returncode}")
    except Exception as exc:
        data.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        _finish(data)


def _drain():
    while True:
        data, lease = _pending.get()
        try:
            run_job(data)
        except Exception as exc:
            print(f"[任务] {data['job_id']} 状态写入失败：{exc}", file=sys.stderr)
        finally:
            lease.release()
            _pending.task_done()


def _owner_lock(jid, attempt, role="owner"):
    if not re.fullmatch(r"[0-9a-f]{32}", str(attempt)):
        raise ValueError("无效的任务执行编号")
    return _lock(f"{jid}/.{role}-{attempt}.lock", timeout=0)


def _active(data):
    if data.get("status") not in ("queued", "running") or not data.get("attempt"):
        return False
    # 先查提交进程，再查已接手的独立进程，避免交接时误判失联。
    for role in ("owner", "watch"):
        try:
            with _owner_lock(data["job_id"], data["attempt"], role):
                pass
        except TimeoutError:
            return True
    return False


def job_status(job_id):
    data = read_job(job_id)
    if data and data.get("attempt") and data["status"] not in _TERMINAL and not _active(data):
        # 读取与探测之间可能刚好完成或重试，先复查再给出恢复提示。
        latest = read_job(job_id)
        if latest != data:
            return latest
        return dict(data, status="failed", interrupted=True,
                    error="任务进程已中断。确认原管线已结束后，可用相同路径和参数重新提交")
    return data


def _submit(data):
    global _worker
    if not _worker or not _worker.is_alive():
        _worker = threading.Thread(target=_drain, daemon=True, name="av2m-runner")
        _worker.start()
    lease = _owner_lock(data["job_id"], data["attempt"])
    lease.acquire()
    try:
        write_job(data["job_id"], data)
        _pending.put_nowait((data.copy(), lease))
    except Exception:
        lease.release()
        raise


def cancel_job(job_id):
    with _lock(".state.lock"):
        data = job_status(job_id)
        if not data:
            raise ValueError(f"没有这个任务：{job_id}")
        if data["status"] == "queued":
            data.update(status="cancelled", cancelled_at=now(), finished_at=now())
            write_job(job_id, data)
        elif data["status"] == "running" and data.get("attempt"):
            data["cancel_requested"] = True
            write_job(job_id, data)
        else:
            return data["status"], False
    # 等待监控进程确认。超时仍返回 running，避免误报已经停止。
    until = time.monotonic() + 2
    while data["status"] == "running" and time.monotonic() < until:
        time.sleep(0.05)
        current = read_job(job_id)
        if not current or current.get("attempt") != data.get("attempt"):
            break
        data = current
    return data["status"], data.get("killed", False)


def _reusable(jid, job):
    if job.get("status") != "completed" or not job.get("result_hash"):
        return False
    folder = job_dir(jid)
    try:
        if state.file_hash(folder / "result.json") != job["result_hash"]:
            return False
        for name, expected in job["artifact_hashes"].items():
            if state.file_hash(Path(name)) != expected:
                return False
            if Path(name).suffix == ".md" and state.file_hash(folder / "transcript.md") != expected:
                return False
        return True
    except (OSError, KeyError):
        return False


def start_job(path, options):
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise ValueError(f"文件不存在：{src}")
    require_pydantic()
    opts = options if isinstance(options, TranscribeOptions) else TranscribeOptions(**options)
    flat = opts.to_cli()
    for key in ("output", "speaker_db"):
        if flat.get(key) and not (key == "speaker_db" and flat[key] == "auto"):
            flat[key] = str(Path(flat[key]).expanduser().resolve())
    jid = job_key(src, flat)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    # 大文件校验在全局锁外完成，避免阻塞其他任务的取消、完成和提交。
    checked = read_job(jid) or {}
    reusable = _reusable(jid, checked)
    with _lock(".state.lock"):
        existing = read_job(jid) or {}
        if reusable and existing == checked:
            return jid, dict(existing, reused=True)
        if existing != checked and _reusable(jid, existing):
            return jid, dict(existing, reused=True)
        if _active(existing):
            return jid, dict(existing, reused=True)
        if _pending.full():
            raise ValueError("转写队列已满，请稍后重试")
        cmd = build_cmd(src, flat) + ["--json", "--include-transcript"]
        data = {"job_id": jid, "source": str(src), "options": flat, "attempt": uuid.uuid4().hex,
                "command": cmd, "status": "queued", "created_at": now(),
                "output": flat.get("output") or str(src.parent / "separated_out")}
        _submit(data)
        try:
            prune_jobs()
        except Exception as exc:
            print(f"[warn] 任务目录清理失败：{type(exc).__name__}: {exc}", file=sys.stderr)
    return jid, data


def read_transcript(job):
    """新任务只读本次运行快照。旧任务的候选不唯一时拒绝猜测。"""
    if job.get("attempt"):
        if job.get("status") != "completed":
            return None, None
        cands = [job_dir(job["job_id"]) / "result.json"]
    elif job.get("output") and job.get("source"):
        out = Path(job["output"])
        stem = Path(job["source"]).stem
        base = Path(job["work_dir"]) if job.get("work_dir") else out / stem
        cands = list(base.glob("转写结果*.json"))
        if not cands:
            cands = [out / f"转写结果-{stem}.json"]
        if len(cands) != 1:
            return None, None
    else:
        return None, None
    path = cands[0]
    try:
        raw = path.read_bytes()
        if job.get("result_hash") and hashlib.sha256(raw).hexdigest() != job["result_hash"]:
            raise ValueError("转写快照校验失败，请重新提交")
        data = json.loads(raw)
        if not isinstance(data, dict) or not data:
            return None, None
        field = "lines" if data.get("lines") else "segments"
        data["lines"] = transcript_pages.normalize(data.get(field) or [], field)
        if not data["lines"] and data.get("text"):
            data["lines"] = [{"text": data["text"], "spk": None, "start_ms": 0, "end_ms": 0}]
        return data, path
    except (OSError, ValueError):
        return None, None


def read_page(job, offset, limit):
    if offset < 0 or limit < 1:
        raise ValueError("offset 须非负，limit 必须大于 0")
    if job.get("status") == "completed" and job.get("pages_hash"):
        path = job_dir(job["job_id"]) / "result.json"
        try:
            result = transcript_pages.read_page(path, job, offset, limit)
        except FileNotFoundError:
            return None
        if result is not None:
            return (*result, path)
    payload, path = read_transcript(job)
    if not payload:
        return None
    rows = payload["lines"]
    return (rows[offset:offset + limit], len(rows), payload.get("speakers"),
            payload.get("overlaps") or [], path)


def _jobs():
    if not JOBS_DIR.is_dir():
        return
    for d in JOBS_DIR.iterdir():
        if not d.is_dir() or d.is_symlink() or d.resolve().parent != JOBS_DIR.resolve():
            continue
        try:
            data = state.read_state(d / "job.json")
        except OSError:
            continue
        if data.get("job_id") == d.name and re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", d.name):
            yield d, data


def list_recent(limit=20):
    if limit < 1:
        raise ValueError("limit 必须大于 0")
    jobs = [data for _, data in _jobs()]
    jobs.sort(key=lambda j: j.get("created_at") or "", reverse=True)
    recent = jobs[:limit]
    for i, job in enumerate(recent):
        if job.get("attempt") and job.get("status") not in _TERMINAL:
            recent[i] = job_status(job["job_id"]) or job
    return recent


# ---- 任务目录清理 ----------------------------------------------------------
# 每个 job 一个目录，内含 job.json 与 run.log（长素材可达数百 MB）。此前没有任何
# 清理逻辑，长期用 MCP 跑批会让 ~/.av2m/jobs 无限增长。
# 保留策略按「数量」而非时长：查询按时间倒序取最近 N 个，保数量就能覆盖真实使用；
# 按天数删会在闲置一段时间后把还能查的历史一起清掉。

JOBS_KEEP = int(os.environ.get("AV2M_JOBS_KEEP") or 50)
# run.log 超出此大小则只留尾部，避免单个长任务把日志撑到几百 MB
RUN_LOG_MAX_BYTES = int(os.environ.get("AV2M_LOG_MAX_BYTES") or (2 << 20))


def trim_run_log(path: Path, max_bytes: int = RUN_LOG_MAX_BYTES) -> int:
    """日志超限时只保留尾部，返回释放的字节数。文件不存在或未超限返回 0。

    为什么留尾部而不是头部：排障看的是最近的报错，任务开头的模型加载日志没有诊断价值。
    """
    try:
        size = path.stat().st_size
    except OSError:
        return 0
    if max_bytes <= 0 or size <= max_bytes or path.is_symlink():
        return 0
    try:
        with path.open("rb") as f:
            f.seek(size - max_bytes)
            tail = f.read()
        nl = tail.find(b"\n")            # 从下一个换行开始，避免留半行
        if 0 <= nl < len(tail) - 1:
            tail = tail[nl + 1:]
        path.write_bytes(tail)
        return size - len(tail)
    except OSError:
        return 0


def prune_jobs(keep: int = None, log=None) -> dict:
    """仅处理已终止、归属明确且只含已知文件的任务，调用方持有状态锁。"""
    keep = JOBS_KEEP if keep is None else keep
    if keep < 0:
        raise ValueError("保留数量不能为负数")
    log = log or (lambda m: None)
    known = {"job.json", "run.log", "timeline.html", "result.json", "transcript.md", transcript_pages.INDEX_NAME}
    finished = []
    kept = removed = freed = 0
    for folder, data in _jobs():
        if data.get("status") not in _TERMINAL:
            kept += 1
            continue
        finished.append((data.get("created_at") or "", folder))
    for i, (_, folder) in enumerate(sorted(finished, reverse=True)):
        try:
            files = list(folder.iterdir())
            if i < keep:
                freed += trim_run_log(folder / "run.log")
            elif all((f.name in known or re.fullmatch(r"\.(?:owner|watch)-[0-9a-f]{32}\.lock", f.name))
                     and f.is_file() and not f.is_symlink() for f in files):
                # 禁止递归删除，意外混入的用户文件永远保留。
                for f in sorted(files, key=lambda f: f.name == "job.json"):
                    size = f.stat().st_size
                    f.unlink()
                    freed += size
                folder.rmdir()
                removed += 1
                continue
        except OSError as exc:
            log(f"[warn] 任务清理失败 {folder.name}：{type(exc).__name__}")
        kept += 1
    return {"removed": removed, "kept": kept, "freed_bytes": freed}


def build_server():
    try:
        # SDK 1.x 叫 FastMCP，2.x 改名为 MCPServer 且挪到 mcp.server.mcpserver。
        # 两个都试：用户 `uv sync --extra mcp` 装的是最新版（2.x），
        # 而本机历史环境可能还是 1.x，两边都要能起。
        try:
            from mcp.server.fastmcp import FastMCP, Context      # SDK 1.x
        except ImportError:
            from mcp.server.mcpserver import MCPServer as FastMCP, Context  # SDK 2.x
        from mcp.types import ToolAnnotations
    except ImportError:
        raise SystemExit("需要 MCP Python SDK：pip install mcp（或 uv sync --extra mcp）")
    mcp = FastMCP("av-to-minutes")
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))

    # —— 输出模型：schema 由类型注解自动生成，返回时由框架校验 ——
    # 声明 outputSchema 后客户端能按 schema 校验，字段名也成了稳定契约。
    class StartOut(BaseModel):
        job_id: str
        status: str
        reused: bool = False
        output: Optional[str] = None
        message: str

    class StatusOut(BaseModel):
        job_id: str
        status: str
        interrupted: bool = False
        source: Optional[str] = None
        created_at: Optional[str] = None
        started_at: Optional[str] = None
        finished_at: Optional[str] = None
        exit_code: Optional[int] = None
        error: Optional[str] = None
        log: Optional[str] = None
        waited_seconds: float = 0.0

    class ResultOut(BaseModel):
        status: str
        total: int = 0
        offset: int = 0
        next_offset: Optional[int] = None
        has_more: bool = False
        speakers: Optional[list] = None
        overlaps: Optional[list] = None
        segments: list = []
        result_file: Optional[str] = None
        note: str

    class CancelOut(BaseModel):
        job_id: str
        status: str
        killed: bool

    class ListOut(BaseModel):
        jobs: list
        count: int

    class SearchOut(BaseModel):
        exit_code: int
        output: str

    class TimelineOut(BaseModel):
        exit_code: int
        path: Optional[str] = None
        output: str = ""
        status: Optional[str] = None
        error: Optional[str] = None

    class MinutesExportOut(BaseModel):
        exit_code: int
        exported: bool
        json_path: Optional[str] = None
        action_items: int = 0
        decisions: int = 0
        sections: int = 0
        verdict: Optional[str] = None
        output: str = ""

    class MinutesEvalOut(BaseModel):
        exit_code: int
        verdict: Optional[str] = None
        metrics: Optional[dict] = None
        failed_checks: list = []
        unjudged: list = []
        output: str = ""

    # redirect_stdout 影响整个进程，并发调用时避免互相读到另一条请求的输出。
    module_lock = threading.Lock()

    def _run_module(fn, argv):
        """跑一个带 main(argv) 的 tools 模块，捕获 stdout 与 SystemExit。"""
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with module_lock, redirect_stdout(buf):
            try:
                rc = fn(argv)
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
            except Exception as e:               # 工具内部异常不该炸掉整个 server
                rc = 1
                print(f"{type(e).__name__}: {e}", file=buf)
        return rc, buf.getvalue()

    @mcp.tool(
        structured_output=True,
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                                    idempotentHint=True, openWorldHint=False),
    )
    def transcribe_start(path: str, options: Optional[TranscribeOptions] = None) -> StartOut:
        """提交转写任务，立即返回 job_id，不等转写跑完。

        何时用：用户给了音视频文件、要转文字或要会议原文时。文件必须是服务端本机可读的绝对路径。
        何时不用：只想查已有任务状态用 transcribe_status；只想取结果用 transcribe_result。
        幂等：同一源路径、文件指纹与配置重复提交会直接复用已有任务（reused=true），不会重复烧算力。
        长任务：本调用只投递，立刻返回。随后用 transcribe_status 轮询，status 为 completed 再取结果。
        """
        jid, data = start_job(path, options or TranscribeOptions())
        return StartOut(
            job_id=jid, status=data.get("status") or "queued",
            reused=bool(data.get("reused")), output=data.get("output"),
            message=("已复用既有任务，状态为 completed 后用 transcribe_result 取结果"
                     if data.get("reused") else
                     "任务已提交，用 transcribe_status 轮询直至 status=completed"),
        )

    @mcp.tool(
        structured_output=True,
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                    idempotentHint=True, openWorldHint=False),
    )
    async def transcribe_status(job_id: str, wait_seconds: int = 0, ctx: Context = None) -> StatusOut:
        """查询任务状态，可选有界长轮询等待。

        何时用：提交任务后跟进进度；或想知道任务为何失败（看 error 与 log 路径）。
        何时不用：要取转写内容用 transcribe_result——本工具只回状态，不回逐段文本。
        长轮询：wait_seconds 大于 0 时最多等这么久，任务提前结束就提前返回。
        上限按客户端能力收紧到 25 秒——2026-11-26 在 ZCode 实测：设 60 秒时
        客户端 30 秒就掐断调用并报 timeout，等待全白费。默认 0 即立即返回。
        状态取值：queued / running / completed / failed / cancelled。
        interrupted=true 表示调度与监控均已退出，确认原管线已停止后可重新提交相同请求。
        """
        wait = max(0, min(int(wait_seconds or 0), WAIT_SECONDS_MAX))
        started = time.monotonic()
        data = job_status(job_id)
        if not data:
            raise ValueError(f"没有这个任务：{job_id}")
        # 有界长轮询：状态进入终态或等待用尽即返回
        while wait > 0:
            st = data.get("status")
            if st in ("completed", "failed", "cancelled"):
                break
            elapsed = time.monotonic() - started
            if elapsed >= wait:
                break
            if ctx is not None:
                # progress 必须递增，且完成即停——这里按秒推进
                try:
                    await ctx.report_progress(progress=round(elapsed, 1), total=float(wait),
                                              message=f"{st}，已等 {elapsed:.0f}/{wait}s")
                except Exception:
                    pass                      # 客户端不支持 progress 时静默降级，不影响轮询
            await asyncio.sleep(min(1.0, wait - elapsed))
            data = job_status(job_id) or data
        out = {k: data.get(k) for k in
               ("job_id", "status", "source", "created_at", "started_at",
                "finished_at", "exit_code", "error")}
        out["log"] = str(job_dir(job_id) / "run.log")
        out["interrupted"] = bool(data.get("interrupted"))
        out["waited_seconds"] = round(time.monotonic() - started, 2)
        return StatusOut(**out)

    @mcp.tool(
        structured_output=True,
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                    idempotentHint=True, openWorldHint=False),
    )
    def transcribe_result(job_id: str, offset: int = 0, limit: int = 200) -> ResultOut:
        """分页取逐段转写结果。新任务完成后从其专属快照读取。

        何时用：任务已投递、要读逐段文本时。也用于分段续读长音频——两小时会议轻松上千段。
        何时不用：任务刚提交还没产出任何结果时先调 transcribe_status。
        分页语义：has_more 为 true 说明后面还有内容，必须继续用 next_offset 拉取直到 has_more 为 false，
        才能对整段素材下结论。只拿一页就总结会漏掉后半程，并对未覆盖部分错判为「未提及」。
        """
        data = read_job(job_id)
        if not data:
            raise ValueError(f"没有这个任务：{job_id}")
        result = read_page(data, offset, limit)
        if result is None:
            note = "无法确定对应结果，请重新提交" if data.get("status") == "completed" else "任务未成功完成，请查询状态"
            return ResultOut(status=data.get("status") or "unknown", note=note)
        page, total, speakers, overlaps, path = result
        end = offset + len(page)
        has_more = end < total
        return ResultOut(
            status=data.get("status"), total=total, offset=offset,
            next_offset=end if has_more else None, has_more=has_more,
            speakers=speakers, overlaps=overlaps,
            segments=page, result_file=str(path),
            note=(f"还有 {total - end} 段未取，用 offset={end} 继续；"
                  f"未拉完全部段落前不要总结，也不要对未覆盖部分断言「未讨论」"
                  if has_more else
                  f"已取完全部 {total} 段，可以基于这些内容做总结"),
        )

    @mcp.tool(
        structured_output=True,
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True,
                                    idempotentHint=False, openWorldHint=False),
    )
    def transcribe_cancel(job_id: str) -> CancelOut:
        """取消一个正在跑的任务，终止子进程并保留已落盘的分块与部分结果。

        何时用：投错素材、参数错了、或用户明确不要了。
        何时不用：任务已完成就用不到它，取消不会删除已有产物。
        可逆性：不可撤销，但素材与参数都在，重新 transcribe_start 即可重跑，因此是可恢复操作。
        """
        status, killed = cancel_job(job_id)
        return CancelOut(job_id=job_id, status=status, killed=killed)

    @mcp.tool(
        structured_output=True,
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                    idempotentHint=True, openWorldHint=False),
    )
    def transcribe_list(limit: int = 20) -> ListOut:
        """列出最近的转写任务（按创建时间倒序）。

        何时用：想知道有哪些任务、找某个素材对应的 job_id、或确认之前的任务是否完成。
        何时不用：已知 job_id 时直接 transcribe_status 更省往返。
        与 transcribe_status 的区别：本工具一次回多个任务的摘要，不含逐段内容与错误详情。
        """
        rows = [{k: j.get(k) for k in ("job_id", "status", "source", "created_at")}
                for j in list_recent(limit)]
        return ListOut(jobs=rows, count=len(rows))

    @mcp.tool(
        structured_output=True,
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                    idempotentHint=True, openWorldHint=False),
    )
    def search_meetings(query: str, speaker: Optional[str] = None,
                        since: Optional[str] = None, limit: int = 20) -> SearchOut:
        """跨会议检索已索引的转写稿与纪要（SQLite FTS5 全文检索）。

        何时用：用户问「上次谁提过某件事」、要跨多个会议找某个词的上下文。
        何时不用：只想看单个任务的转写内容用 transcribe_result；索引为空时先 index_meetings。
        参数：query 关键词用空格分隔多个词；speaker 按说话人过滤；since 形如 2026-11 限定月份之后。
        """
        import meeting_index
        argv = ["search", *query.split()]
        if speaker:
            argv += ["--speaker", speaker]
        if since:
            argv += ["--since", since]
        argv += ["--limit", str(limit)]
        rc, out = _run_module(meeting_index.main, argv)
        return SearchOut(exit_code=rc, output=out)

    @mcp.tool(
        structured_output=True,
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                                    idempotentHint=True, openWorldHint=False),
    )
    def index_meetings(path: str) -> SearchOut:
        """把目录或单个文件加入跨会议检索索引。

        何时用：首次使用、或新增了会议产物后，让 search_meetings 能检索到它们。
        何时不用：已经索引过且文件未变——本工具按 mtime 跳过未变化文件，重复调用无副作用。
        产物落 ~/.av2m/meetings.db，可用 AV2M_INDEX 覆盖位置。
        """
        import meeting_index
        rc, out = _run_module(meeting_index.main, ["add", path])
        return SearchOut(exit_code=rc, output=out)

    @mcp.tool(
        structured_output=True,
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                                    idempotentHint=True, openWorldHint=False),
    )
    def render_timeline(job_id: str, output: Optional[str] = None) -> TimelineOut:
        """为某个任务生成说话人泳道图（HTML 片段），返回文件路径。

        何时用：需要直观展示「谁在什么时候说话、重叠多少」；或要交给支持内联渲染的宿主展示。
        何时不用：只需要文字内容时不必生成图。
        前提：任务必须有说话人分离结果（会议模式或 --diarize），否则无话可画。
        """
        data = read_job(job_id)
        if not data:
            raise ValueError(f"没有这个任务：{job_id}")
        payload, src = read_transcript(data)
        if not src:
            return TimelineOut(exit_code=1, status=data.get("status"),
                               error="转写结果尚未落盘，等任务完成后再试")
        out = Path(output) if output else (job_dir(job_id) / "timeline.html")
        import speaker_timeline
        rc, log = _run_module(speaker_timeline.main, [str(src), "-o", str(out)])
        return TimelineOut(exit_code=rc, path=str(out), output=log)

    @mcp.tool(
        structured_output=True,
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                                    idempotentHint=True, openWorldHint=False),
    )
    def export_minutes(minutes: str, source: Optional[str] = None,
                       out: Optional[str] = None) -> MinutesExportOut:
        """把写好的会议纪要导出成结构化 JSON（待办表、决策列表、各节文本）。

        何时用：纪要靠会话内 AI 按模板写出后，下游要同步任务、跨会跟踪或做报表时。
        何时不用：纪要还没写出来；或只想校验格式而不需要 JSON 用 eval_minutes。
        参数：minutes 是纪要 md/docx 路径；source 是原始转写稿路径，给它能额外算溯源类指标；
        out 是 JSON 落盘位置，不填则落在纪要同目录。技能未安装时退出码非零并说明原因。
        """
        import minutes_quality
        argv = ["--export", minutes]
        if out:
            argv += ["--out", out]
        if source:
            argv += ["--source", source]
        rc, log = _run_module(minutes_quality.main, argv)
        # 从导出结果里回填计数，让 agent 不必解析 stdout
        json_path = Path(out) if out else Path(minutes).with_suffix(".json")
        n_items = n_dec = n_sec = 0
        verdict = None
        if rc == 0 and json_path.is_file():
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                n_items = len(payload.get("action_items") or [])
                n_dec = len(payload.get("decisions") or [])
                n_sec = len(payload.get("sections") or {})
                verdict = payload.get("document_status")
            except ValueError:
                pass
        return MinutesExportOut(
            exit_code=rc, exported=rc == 0 and json_path.is_file(), json_path=str(json_path),
            action_items=n_items, decisions=n_dec, sections=n_sec,
            verdict=verdict, output=log)

    @mcp.tool(
        structured_output=True,
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                    idempotentHint=True, openWorldHint=False),
    )
    def eval_minutes(minutes: str, source: Optional[str] = None,
                     gate: bool = False) -> MinutesEvalOut:
        """对会议纪要跑质量门禁：编造数字、责任人溯源率、数字覆盖率、必填节齐全度、出处覆盖率。

        何时用：纪要写完要验收时；想让「这份纪要是否可信」变成可判定的结论时。
        何时不用：还没有纪要；或只要结构化 JSON 用 export_minutes。
        限制：只做能机械判定的指标。语义忠实度、无依据量化、说话人张冠李戴三类需读语义，
        会出现在 unjudged 字段里，不要把它们当成「已评估且通过」。
        gate=true 时任一机械指标不达标即退出码非零，可直接当 CI 门禁用；gate=false（默认）
        退出码只反映「评测是否跑成」，判断结论一律看 verdict 与 failed_checks，
        不要用 exit_code 判断纪要是否合格。
        """
        import minutes_eval
        if not source:
            # 没给原文时评测会大量误判「编造数字」，明确要求补齐
            raise ValueError("eval_minutes 需要 source 参数（原始转写稿路径），"
                             "否则数字溯源类指标全部失真")
        from minutes_quality import read_source_text
        rep = minutes_eval.evaluate(Path(minutes), read_source_text(Path(source)))
        rc = int(gate and rep["verdict"] != "pass")
        log = minutes_eval.render_report(rep)
        failed = [k for k, ok in (rep.get("checks") or {}).items() if ok is False]
        return MinutesEvalOut(exit_code=rc, verdict=rep.get("verdict"),
                              metrics=rep.get("metrics"), failed_checks=failed,
                              unjudged=rep.get("unjudged") or [], output=log)

    # —— P2-6：把成稿挂成资源，agent 按需拉片段而不是一次塞全文 ——
    @mcp.resource("meeting://{stem}/transcript", mime_type="text/markdown")
    def resource_transcript(stem: str) -> str:
        """某个会议的转写稿全文（按素材名 stem 定位）。"""
        p = _find_artifact(stem, ("转写文稿", "会议原文"), (".md",))
        if not p:
            raise ValueError(f"找不到 {stem} 的转写稿")
        return p.read_text(encoding="utf-8", errors="replace")

    @mcp.resource("meeting://{stem}/minutes", mime_type="text/markdown")
    def resource_minutes(stem: str) -> str:
        """某个会议的纪要全文（按素材名 stem 定位）。"""
        p = _find_artifact(stem, ("会议纪要",), (".md",))
        if not p:
            raise ValueError(f"找不到 {stem} 的纪要")
        return p.read_text(encoding="utf-8", errors="replace")

    @mcp.resource("meeting://{stem}/timeline", mime_type="text/html")
    def resource_timeline(stem: str) -> str:
        """某个会议的说话人泳道图 HTML 片段（需先渲染过）。"""
        p = _find_artifact(stem, ("时间轴", "timeline"), (".html",))
        if not p:
            raise ValueError(f"找不到 {stem} 的泳道图，先调 render_timeline 生成")
        return p.read_text(encoding="utf-8", errors="replace")

    return mcp


def _find_artifact(stem: str, prefixes, exts):
    """按 job_id 精确定位，素材名重复时拒绝跨任务猜测。"""
    if not stem or stem in (".", "..") or any(x in stem for x in ("/", "\\", ":")):
        return None
    exact = read_job(stem) if re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", stem) else None
    jobs = [exact] if exact else [j for _, j in _jobs() if Path(j.get("source", "")).stem == stem]
    matches = set()
    for job in jobs:
        folder = job_dir(job["job_id"])
        name = Path(job.get("source", "")).stem
        if job.get("attempt") and job.get("status") != "completed":
            continue
        if "timeline" in prefixes and (folder / "timeline.html").is_file():
            matches.add(folder / "timeline.html")
            continue
        if job.get("attempt") and "转写文稿" in prefixes:
            if job.get("status") == "completed" and (folder / "transcript.md").is_file():
                matches.add(folder / "transcript.md")
            continue
        if not name or not job.get("output"):
            continue
        out = Path(job["output"])
        bases = [Path(job["work_dir"])] if job.get("work_dir") else [out / name, out]
        for base in bases:
            for prefix in prefixes:
                for ext in exts:
                    p = base / f"{prefix}-{name}{ext}"
                    if p.is_file():
                        matches.add(p)
            if "timeline" in prefixes and (base / f"{name}.html").is_file():
                matches.add(base / f"{name}.html")
    if len(matches) > 1:
        raise ValueError("存在多份同名产物，请使用 job_id")
    return next(iter(matches), None)


def main():
    server = build_server()
    server.run()


if __name__ == "__main__":
    main()
