"""仅发布本次生成的 Word 文件。用独立工作目录隔离旧成稿和用户资料。"""
import os
from pathlib import Path
import re
import shutil
import tempfile
from xml.etree import ElementTree
from zipfile import ZipFile


def validate_docx(path):
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".docx":
        raise RuntimeError(f"未生成 Word 成稿，请检查排版日志：{path.name}")
    with ZipFile(path) as package:
        if package.testzip() is not None:
            raise RuntimeError(f"Word 文件损坏：{path.name}")
        body = ElementTree.fromstring(package.read("word/document.xml"))
        if not any((node.text or "").strip() for node in body.iterfind(".//{*}t")):
            raise RuntimeError(f"Word 正文为空：{path.name}")


def normalize_generated_styles(path):
    """修复排版器默认样式的 OOXML 元素顺序。只处理本次生成的原文，不动用户附稿。"""
    with ZipFile(path) as package:
        if "word/styles.xml" not in package.namelist():
            return
        styles = package.read("word/styles.xml")
        ordered = re.sub(rb'(<w:sz [^>]+/>)(<w:color [^>]+/>)', rb'\2\1', styles)
        if ordered == styles:
            return
        corrected = path.with_suffix(".ordered.docx")
        with ZipFile(corrected, "x") as output:
            for item in package.infolist():
                data = ordered if item.filename == "word/styles.xml" else package.read(item)
                output.writestr(item, data)
    corrected.replace(path)


def publish(path: Path, destination: Path):
    """同卷原子发布。重名另存，绝不覆盖已有文件，包括并发交付。"""
    validate_docx(path)
    destination.mkdir(parents=True, exist_ok=True)
    for number in range(1, 10001):
        name = path.name if number == 1 else f"{path.stem}（{number}）.docx"
        target = destination / name
        try:
            if os.name == "nt":
                path.rename(target)  # Windows 目标已存在时拒绝替换
            else:
                os.link(path, target)
        except FileExistsError:
            continue
        return target
    raise FileExistsError(f"同名稿件过多：{path.name}")


def deliver(folder, render, companion=None):
    """render 只写独占的临时子目录。仅转换明确指定的 Markdown 附稿，Word 附稿原样交付。"""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".av2m-", dir=folder) as tmp:
        root = Path(tmp)
        extra = None
        if companion is not None:
            as_md = companion.suffix.lower() == ".md"
            extra = root / "companion" / (companion.with_suffix(".docx").name if as_md else companion.name)
            extra.parent.mkdir()
            if as_md:
                from word_layout import render_word
                render_word(companion, extra)
            else:
                validate_docx(companion)
                shutil.copyfile(companion, extra)
            validate_docx(extra)
        original = render(root)
        if not original.resolve().is_relative_to(root.resolve()):
            raise RuntimeError("原文不在本次任务目录中")
        validate_docx(original)
        normalize_generated_styles(original)
        paths = [publish(original, folder)]
        if extra is not None:
            paths.append(publish(extra, folder))
        return paths
