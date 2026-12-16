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
    groups = {}
    for source in dict.fromkeys(Path(path).resolve() for path in paths):
        # 目录仍用原有递归入口。多选文件绝不扩展成父目录扫描。
        is_dir = source.is_dir()
        folder = (source if is_dir else source.parent) / "separated_out"
        groups.setdefault((folder, is_dir), []).append(source)
    failed = 0
    for (folder, _), sources in groups.items():
        print(f"处理 {len(sources)} 个输入\n输出 {folder}", flush=True)
        extra = [arg for source in sources[1:] for arg in ("--also-file", str(source))]
        result = subprocess.run([sys.executable, str(PIPE), str(sources[0]), *extra, "--meeting",
                                 "--require-gpu", "--asr-engine", "qwen",
                                 "--auto-separate", "--docx-only", "-o", str(folder)])
        failed += int(result.returncode != 0)
    if paths:
        print(f"处理结束，含失败项的批次 {failed} 个。交付目录仅新增 Word 成稿。")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
