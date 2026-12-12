"""Windows 双击选文件或拖入文件、目录，始终使用本地 Qwen 与 CUDA。"""
from pathlib import Path
import subprocess
import sys

PIPE = Path(__file__).resolve().parents[1] / "av_to_transcript_and_minutes.py"


def main(paths):
    if not paths:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        paths = filedialog.askopenfilenames(title="选择会议录音或视频，可多选")
        root.destroy()
    failed = 0
    for path in paths:
        source = Path(path).resolve()
        folder = (source if source.is_dir() else source.parent) / "separated_out"
        print(f"处理 {source}\n输出 {folder}", flush=True)
        result = subprocess.run([sys.executable, str(PIPE), str(source), "--meeting",
                                 "--require-gpu", "--asr-engine", "qwen",
                                 "--auto-separate", "--log", "-o", str(folder)])
        failed += int(result.returncode != 0)
    if paths:
        print(f"处理结束，失败输入 {failed} 个。会议原文与纪要提炼任务见输出目录 manifest.json。")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
