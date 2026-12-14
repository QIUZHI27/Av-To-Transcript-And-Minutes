#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""asr_worker.py — 常驻 ASR 子进程的协议客户端。

为什么要单独一个模块：这段逻辑（拉起子进程 / 按行收发 JSON / 超时与回退）与识别
引擎本身无关，任何「一次加载、多次调用」的子进程协议都适用。放在 2400 行的主管线里
既不好单独测试，也让加新能力时继续膨胀主文件。

设计约束：本模块**不 import 主管线**。环境构造与降级日志由调用方注入——
  env_factory()        返回子进程环境 dict（主管线要锁 UTF-8、设 CUDA 分配器参数）
  on_degraded(name, exc)  探测失败时的降级回调（主管线按「能力+异常类型」去重）

这样它可以独立单测，也不会在 import 时把主管线的重依赖拉进来。

协议：一行一个 JSON。
  请求  {"audio": "<绝对路径>", "args": ["--meeting", ...]}
        {"op": "shutdown"}
  应答  {"ok": true/false, "error": "...", "stdout": "..."}
stdout 是协议通道，所以子进程的日志必须走 stderr（由主管线在拉起时保证）。
"""
import json
import subprocess
import sys
import threading
from pathlib import Path

# 超时系数：转写慢于实时 3 倍即判卡死。111 分钟素材在 8GB 卡上实测约 10 分钟
# （约 0.1 倍实时），30 倍余量足够覆盖模型加载与长块；真正卡死时不会跑满。
TIMEOUT_PER_AUDIO_SEC = 3.0
# 超时下限：再短的素材也要给足模型加载时间（首次加载 Qwen3-ASR 约 5 秒，pyannote 更久）
MIN_TIMEOUT_S = 120.0
# 读不出素材时长时的兜底估值
FALLBACK_DURATION_S = 600.0


class AsrWorker:
    """常驻 ASR 子进程：一次加载模型，批量素材复用。

    改造前每个素材起一个 qwen_asr 子进程，每次都重载主引擎（Qwen3-ASR 3.8GB）。
    批量 N 个素材即 N 次加载，而加载耗时与显存占用都与素材数无关，纯属重复支出。
    这里拉起一个 worker 用 stdin/stdout 传 JSON 任务，模型在进程内常驻。

    worker 不可用时（崩溃、超时、协议不符）由调用方回退到逐文件子进程，
    保证这次优化最坏情况等价于改造前，不会引入新的失败面。

    读应答必须带超时：worker 崩溃时 readline() 会立刻返回空串，但**卡死不等于崩溃**
    ——模型 hang、CUDA 设备丢失、进程被系统挂起时 poll() 仍是 None，readline() 永久
    阻塞，整批任务无声挂住且没有任何日志（2026-12-05 排查确认）。超时后 kill worker
    并标记 broken，让调用方回退逐文件重跑这一份。
    """

    def __init__(self, script: Path, env_factory=None, on_degraded=None,
                 verbose: bool = False, timeout_s: float = None):
        self.script = script
        self.verbose = verbose
        self.timeout_s = timeout_s          # None = 按素材时长自适应
        self._env_factory = env_factory or (lambda: None)
        self._on_degraded = on_degraded
        self.proc = None
        self._reader = None
        self.broken = False
        self.jobs = 0

    def _degraded(self, what, exc):
        if self._on_degraded is not None:
            self._on_degraded(what, exc)

    def preload(self):
        """立即返回。预加载不占用协议行，首次 run 仍按原超时处理。"""
        return self._start(preload=True) is not None and not self.broken

    def _start(self, preload=False):
        if self.proc is not None or self.broken:
            return self.proc
        try:
            # stderr 直接继承父进程：worker 的进度/告警/引擎加载日志要进终端与 run.log，
            # 只有协议应答走 stdout 管道（stdout 是协议通道，混入日志会解析失败）
            env = self._env_factory()
            if preload:
                import os
                env = dict(os.environ if env is None else env, AV2M_PRELOAD="1")
            self.proc = subprocess.Popen(
                [sys.executable, str(self.script), "--worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                env=env, bufsize=1)
        except OSError as e:
            print(f"[提示] 常驻转写进程启动失败，回退逐文件模式：{e}", file=sys.stderr)
            self.broken = True
            self.proc = None
        return self.proc

    def _readline_timeout(self, proc, timeout_s):
        """带超时读一行。返回 (line, timed_out)。

        为什么用线程而不是 select：Windows 上 select 只对 socket 有效，管道不支持。
        超时后先终止子进程，再回收读线程，避免在 readline 持锁时阻塞关闭。
        """
        box = {}

        def _reader():
            try:
                box["line"] = proc.stdout.readline()
            except Exception as exc:          # 管道被 kill 时可能抛各类 OSError
                box["error"] = exc
            finally:
                if self.proc is not proc:
                    self._close_pipe(proc.stdout)

        t = self._reader = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout_s)
        if t.is_alive():
            return None, True
        self._reader = None
        if "error" in box:
            return None, False
        return box.get("line"), False

    def _timeout_for(self, audio):
        """按素材时长算超时。读不出时长就按兜底值，不因此失败。"""
        if self.timeout_s is not None:
            return self.timeout_s
        try:
            import soundfile as sf
            dur = float(sf.info(str(audio)).duration)
        except Exception as exc:
            self._degraded("素材时长读取（超时估算按 10 分钟兜底）", exc)
            dur = FALLBACK_DURATION_S
        return max(MIN_TIMEOUT_S, dur * TIMEOUT_PER_AUDIO_SEC)

    def run(self, audio: Path, argv: list):
        """执行一次转写；返回 (ok, error, stdout)。worker 不可用时返回 None 交给调用方回退。"""
        proc = self._start()
        if proc is None or proc.poll() is not None:
            return self._abort()
        try:
            proc.stdin.write(json.dumps({"audio": str(audio), "args": argv},
                                        ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            return self._abort()

        timeout_s = self._timeout_for(audio)
        line, timed_out = self._readline_timeout(proc, timeout_s)
        if timed_out:
            # 卡死与崩溃必须都标记 broken 并 kill：留着这个进程下次还会再挂一次
            print(f"[提示] 常驻转写进程 {timeout_s:g}s 无应答（疑似卡死），"
                  f"正在终止，本份回退逐文件模式", file=sys.stderr)
            return self._abort()
        if not line:
            # worker 在任务中途死掉：标记不可用，让调用方回退重跑这一份
            print("[提示] 常驻转写进程已退出，本份回退逐文件模式", file=sys.stderr)
            return self._abort()
        try:
            resp = json.loads(line)
        except ValueError:
            return self._abort()
        if not isinstance(resp, dict) or not isinstance(resp.get("ok"), bool):
            return self._abort()
        self.jobs += 1
        return resp["ok"], resp.get("error"), resp.get("stdout") or ""

    def _abort(self):
        """协议已不可用，先释放模型和管道，再让调用方回退逐文件模式。"""
        self.broken = True
        self.kill()
        return None

    def _close_pipe(self, stream):
        try:
            if stream is not None and not stream.closed:
                stream.close()
        except OSError as exc:
            self._degraded("关闭转写进程管道", exc)

    def kill(self):
        """强杀 worker 并清空引用。与 close 的区别：close 是优雅退出，这是异常路径。"""
        proc, self.proc = self.proc, None
        if proc is None:
            return
        reader, self._reader = self._reader, None
        try:
            if proc.poll() is None:
                proc.kill()
        except OSError as exc:
            self._degraded("终止常驻转写进程", exc)
        try:
            proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self._degraded("等待常驻转写进程退出", exc)
        finally:
            # wait 只回收进程，父进程的 PIPE 必须单独关闭。stderr 继承自调用方。
            self._close_pipe(proc.stdin)
            if reader is not None and reader.is_alive():
                reader.join(timeout=1)
            # 若孙进程仍持有写端，交给读线程在退出时关闭，主线程不能无限等锁。
            if reader is None or not reader.is_alive():
                self._close_pipe(proc.stdout)

    def close(self):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            self._degraded("请求常驻转写进程退出", exc)
        finally:
            self.kill()


class WorkerPool:
    """进程内单例持有者：整批素材共用一个常驻转写进程。

    脚本路径变化（通常是换引擎）时重建 worker，避免拿旧引擎的进程跑新配置。
    """

    def __init__(self):
        self._worker = None

    def get(self, script, **kwargs):
        if self._worker is None or self._worker.script != script:
            self.shutdown()
            self._worker = AsrWorker(script, **kwargs)
        return self._worker

    def shutdown(self):
        if self._worker is not None:
            self._worker.close()
            self._worker = None
