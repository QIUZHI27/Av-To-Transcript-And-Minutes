"""单个 MCP 任务的监控入口。仅消费父进程通过 stdin 传来的本次请求。"""
import json
from pathlib import Path
import sys

import mcp_server as server


def main():
    request = json.load(sys.stdin.buffer)
    # Windows 将进程当前目录锁到解释器退出。只有管线子进程需要工作目录。
    server.ROOT = Path(request["root"])
    server.JOB_TIMEOUT = request["timeout"]
    server.RUN_LOG_MAX_BYTES = request["log_limit"]
    server._supervise(request["data"])


if __name__ == "__main__":
    main()
