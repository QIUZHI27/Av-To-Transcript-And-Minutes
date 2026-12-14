"""Word 交付回归。仅需项目已有的 python-docx，不依赖模型或外部技能。"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from docx import Document
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import docx_delivery
import word_layout


class WordLayout(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "交付"
        self.source = self.root / "总结-示例.md"
        self.source.write_text("# 示例\n\n## 观察\n\n保留**重点**\n- 简明\n> 结论\n"
                               "| 类别 | 下一步 |\n| --- | :---: |\n"
                               r"| 甲\|乙 | 补充最近一周的数据 |", encoding="utf-8-sig")

    def original(self, folder):
        src = folder / "原文.md"
        src.write_text("# 会议原文\n\n[1:23:45] 小王：**字面**\n\n## 不是标题\n\n"
                       "| 甲 | 乙 |\n| --- | --- |", encoding="utf-8")
        word_layout.render_word(src, src.with_suffix(".docx"), transcript=True)
        return src.with_suffix(".docx")

    def test_transcript_is_literal(self):
        doc = Document(self.original(self.root))
        self.assertEqual([p.text for p in doc.paragraphs],
                         ["会议原文", "[1:23:45] 小王：**字面**", "## 不是标题",
                          "| 甲 | 乙 |", "| --- | --- |"])
        self.assertFalse(doc.tables)
        self.assertTrue(doc.paragraphs[1].runs[1].bold)
        self.assertEqual(doc.paragraphs[2].style.name, "Normal")

    def test_structured_summary_and_cleanup(self):
        old = self.source.read_bytes()
        original, summary = docx_delivery.deliver(self.out, self.original, self.source)
        self.assertEqual({original, summary}, set(self.out.iterdir()))
        self.assertEqual(summary.name, "总结-示例.docx")
        self.assertEqual(self.source.read_bytes(), old)
        doc = Document(summary)
        self.assertEqual([p.text for p in doc.paragraphs], ["示例", "观察", "保留重点", "简明", "结论"])
        self.assertEqual(doc.paragraphs[1].style.name, "Heading 1")
        self.assertTrue(doc.paragraphs[2].runs[1].bold)
        self.assertEqual(doc.paragraphs[3].style.name, "List Bullet")
        table, = doc.tables
        self.assertEqual(table.cell(1, 0).text, "甲|乙")
        self.assertGreater(table.columns[1].width, table.columns[0].width)
        self.assertTrue(table.rows[0]._tr.xpath("./w:trPr/w:tblHeader"))
        self.assertEqual(table.cell(0, 0)._tc.xpath("./w:tcPr/w:shd")[0].get(qn("w:val")), "clear")

    def test_preserves_agent_word(self):
        draft = self.root / "纪要.docx"
        doc = Document()
        doc.add_paragraph("自定义开篇").runs[0].italic = True
        doc.save(draft)
        before = draft.read_bytes()
        _, delivered = docx_delivery.deliver(self.out, self.original, draft)
        self.assertEqual(before, delivered.read_bytes())

    def test_invalid_draft_fails_before_transcribing(self):
        for content in (" \n", "|甲|乙|\n|---|---|\n|少一列|"):
            self.source.write_text(content, encoding="utf-8")
            renderer = Mock()
            with self.assertRaises(ValueError):
                docx_delivery.deliver(self.out, renderer, self.source)
            renderer.assert_not_called()
            self.assertFalse(list(self.out.iterdir()))

    def test_failed_save_preserves_existing_word(self):
        target = self.original(self.root)
        old = target.read_bytes()
        before = set(self.root.iterdir())
        with patch("docx.document.Document.save", side_effect=OSError("磁盘已满")):
            with self.assertRaises(OSError):
                word_layout.render_word(self.source, target)
        self.assertEqual(target.read_bytes(), old)
        self.assertEqual(before, set(self.root.iterdir()))

    def test_standalone_does_not_impose_sections_or_overwrite(self):
        self.source.write_text("一句话即可。", encoding="utf-8")
        self.out.mkdir()
        old = self.out / "总结-示例.docx"
        old.write_bytes(b"keep")
        subprocess.run([sys.executable, word_layout.__file__, self.source, "-o", self.out],
                       check=True, capture_output=True)
        new = self.out / "总结-示例（2）.docx"
        self.assertEqual({old, new}, set(self.out.iterdir()))
        self.assertEqual(old.read_bytes(), b"keep")
        self.assertEqual([p.text for p in Document(new).paragraphs], ["一句话即可。"])

    def test_cli_rejects_wrong_mode_type_and_multiple_companions(self):
        src = self.root / "录音.wav"
        src.touch()
        for args in (["--companion-md", self.source],
                     ["--docx-only", "--companion-docx", self.source],
                     ["--docx-only", "--companion-md", self.source, "--companion-docx", "x.docx"]):
            result = subprocess.run([sys.executable, ROOT / "av_to_transcript_and_minutes.py",
                                     src, *args], capture_output=True)
            self.assertIn(result.returncode, (2, 30))


if __name__ == "__main__":
    unittest.main()
