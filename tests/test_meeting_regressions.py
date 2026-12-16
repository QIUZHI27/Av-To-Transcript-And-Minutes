"""合成文本回归。无需录音、网络或推理设备。"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "skills/funasr-transcribe/scripts"))
import av_to_transcript_and_minutes as pipe
import benchmark_quality as bench
from scripts import meeting_launcher
import minutes_eval as ev
import minutes_quality as quality
from overlap_review import _coincident, candidates, exclusive_chunk, review


def row(spk, text, start=0, end=3000, conf=.99):
    return dict(spk=spk, text=text, start_ms=start, end_ms=end, confidence=conf)


class Transcript(unittest.TestCase):
    def test_keep_answers(self):
        for answer in ("ERP。", "OK", "API", "好。", "对。", "合同抬头是株式会社サクラ，请勿写错。"):
            self.assertIn(answer, pipe.meeting_md({"lines": [row(0, answer)]}, "test"))

    def test_raw_does_not_edit(self):
        lines = [row(0, "嗯，周五发货。"), row(1, "不行。", 3000, 3600),
                 row(0, "再议。", 3600, 4000), dict(row(0, "嗯。", 4000, 4100), raw_text="うん。")]
        text = pipe.meeting_md({"lines": lines}, "test", drop_noise=False, merge_gap_ms=0)
        self.assertEqual(text.count("] 说话人"), 4)
        for wanted in ("嗯，周五发货。", "[00:03] 说话人1：不行。", "うん。"):
            self.assertIn(wanted, text)

    def test_same_text_and_cleaned_filler(self):
        lines = [row(0, "明天发货。", conf=.3), row(1, "明天发货。", 4000, 6100),
                 row(2, "嗯，月底结算。", 9000, 11100, .2)]
        text = pipe.meeting_md({"lines": lines}, "test", .6)
        self.assertEqual(text.count("【待校对】"), 2)
        self.assertIn("说话人0：明天发货。　【待校对】", text)
        self.assertIn("说话人2：月底结算。　【待校对】", text)
        self.assertNotIn("说话人1：明天发货。　【待校对】", text)

    def test_continuation_mark(self):
        lines = [row(0, "测"*199+"。"), row(0, "月底结算。", 3100, 5000, .1)]
        self.assertIn("。\n\n月底结算。　【待校对】", pipe.meeting_md({"lines": lines}, "x", .6))

    def test_inline_mark(self):
        lines = [row(0, "明天发货。"), row(1, "稍等。", 3000, 3300, .1), row(0, "再商量。", 3400, 4200)]
        text = pipe.meeting_md({"lines": lines}, "x", .6)
        self.assertIn("〔说话人1：稍等。〕", text)
        self.assertEqual(text.count("【待校对】"), 1)


class LocalCases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class Minutes(LocalCases):
    def setUp(self):
        super().setUp()
        if not quality._skill_dir():
            self.skipTest("未安装独立纪要技能")
        self.note = self.root / "纪要-样例.md"
        self.sample = "[1:01:35] 甲：陈工负责采购材料，预算为 3768 万元，折扣为 15%。"
        self.body = self.sample.split("：", 1)[1]

    def report(self, body, src=None):
        self.note.write_text("# 会议纪要\n\n## 会议结论\n\n同意采购。\n\n## 会议内容\n\n" + body,
                             encoding="utf8")
        return ev.evaluate(self.note, src or self.sample)

    def test_read_word_and_markdown(self):
        import word_layout
        md = self.root / "原文-样例.md"
        md.write_text("# 会议原文：样例\n\n" + self.sample, encoding="utf8")
        docx = md.with_suffix(".docx")
        word_layout.render_word(md, docx, transcript=True)
        for src in (md, docx):
            text = quality.read_source_text(src)
            self.assertIn(self.body, text)
            report = self.report(self.body, text)
            self.assertEqual(report["verdict"], "pass", report)
            self.assertEqual(report["metrics"]["fact_coverage"], 1)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ev.main([str(self.note), "--source", str(src), "--gate"]), 0)
        docx.write_bytes(b"not word")
        with self.assertRaises(ValueError):
            quality.read_source_text(docx)
        md.write_text(" \n", encoding="utf-8")
        for source in (md, docx, self.root / "missing.md"):
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ev.main([str(self.note), "--source", str(source), "--gate"]), 2)

    def test_six_section_minutes(self):
        import check_minutes_dup as dup
        import meeting_index
        import word_layout
        example = quality._skill_dir() / "references/agenda-example.md"
        if not example.is_file():
            self.skipTest("需要纪要技能 v1.28.0 的六节示例")
        draft = example.read_text(encoding="utf-8")
        src = ("林晓负责完成试样，周宁协办。陈雨负责核对色差，林晓协办。周宁负责寄出样品。"
               "统一验收标准，两种颜色合并寄送。")
        docx = self.note.with_suffix(".docx")
        self.note.write_text(draft, encoding="utf-8")
        word_layout.render_word(self.note, docx)
        for path in (self.note, docx):
            report = ev.evaluate(path, src)
            self.assertEqual(report["verdict"], "pass", report)
            self.assertTrue(report["checks"]["agenda_structure"])
            metrics = report["metrics"]
            self.assertEqual(metrics["section_presence"], 1.0)
            self.assertEqual(metrics["n_decisions"], 3)
            self.assertEqual(metrics["n_action_items"], 3)
            self.assertEqual(metrics["invented_number_list"], [])
            self.assertIsNone(metrics["source_coverage"])
            self.assertIsNone(metrics["status_filled"])
            self.assertNotIn("状态填写率", ev.render_report(report))
            date, rows = meeting_index.extract_minutes_meta(path)
            self.assertEqual(date, "2026-12-16")
            self.assertEqual(len(rows), 3)
            self.assertEqual([it["collaborator"] for it in rows], ["周宁", "林晓", "—"])
            self.assertEqual(meeting_index.extract_action_items(path), rows)
            body = dup.read_any(path)
            self.assertFalse(dup.find_dups(body))
            self.assertTrue(dup.find_dups(body + "\n客户希望在订货前确认面料的手感和颜色。"))
        swapped = draft.replace("| 完成试样 | 林晓 | 周宁 |", "| 完成试样 | 周宁 | 林晓 |")
        self.note.write_text(swapped, encoding="utf-8")
        report = ev.evaluate(self.note, src)
        self.assertEqual(report["verdict"], "fail")
        self.assertIn("周宁", report["metrics"]["owner_issues"][0])
        self.note.write_text(draft.replace("协办人", "优先级"), encoding="utf-8")
        self.assertFalse(ev.evaluate(self.note, src)["checks"]["agenda_structure"])

    def test_hour_and_range(self):
        for anchor in ("[1:01:35]", "[00:35]", "（1:00:12–1:01:35）", "01:01:20,000 --> 01:01:35,000"):
            report = self.report(self.body.replace("15%", "35%"), anchor+" 甲："+self.body)
            self.assertIn("35", report["metrics"]["invented_number_list"])

    def test_unit_object_and_owner_mismatch(self):
        for changed in ("折扣为 3768%。", "预算为 15 万元。", "王工负责采购材料。"):
            self.assertEqual(self.report(changed)["verdict"], "fail")
        rep = self.report("预算为 15 万元。", "[00:41] 甲：折扣为百分之十五。")
        self.assertEqual(rep["metrics"]["fact_coverage"], 0)
        self.assertFalse(rep["checks"]["number_context"])
        sample = self.sample + "\n[1:02:00] 乙：王工负责复核合同。"
        rep = self.report("王工负责采购材料。", sample)
        self.assertTrue(rep["metrics"]["owner_issues"])
        self.assertEqual(rep["metrics"]["owner_groundedness"], 0)
        self.assertIsNone(rep["metrics"]["source_coverage"])
        self.assertIn("未评估", ev.render_report(rep))
        self.assertIsNone(self.report("本周讨论交期。")["metrics"]["owner_groundedness"])
        self.assertIsNone(self.report("项目已经完成。")["metrics"]["owner_groundedness"])
        self.assertIsNone(rep["metrics"]["owner_filled"])
        same_turn = "[00:50] 甲：由王工负责复核合同，陈工负责采购材料。"
        self.assertEqual(self.report("王工负责采购材料。",same_turn)["verdict"], "fail")
        self.assertEqual(self.report("由王工负责复核合同。",same_turn)["verdict"], "pass")


class Benchmark(LocalCases):
    def test_scores(self):
        ref = [row("甲", "明天发货"), row("乙", "月底结算", 3000, 6000)]
        self.assertEqual(bench.cpwer(ref, ref[:1]), .5)
        self.assertEqual(bench.cpwer(ref, []), 1)
        self.assertEqual(bench.cpwer(ref[:1], ref), 1)
        self.assertIsNone(bench.cpwer([*ref, row(2, "")], ref))
        with patch.object(bench, "edit_distance", wraps=bench.edit_distance) as edit:
            data = [row(i, str(i)) for i in range(7)]
            self.assertEqual(bench.cpwer(data, data), 0)
            self.assertEqual(edit.call_count, 49)
        data.append(row(7, "新增"))
        self.assertEqual(bench.cpwer(data, data[::-1]), 0)

    def test_missed_detection(self):
        ref = [row(0, "明天发货"), row(1, "月底结算", 3000, 6000)]
        val, info = bench.der_from_segments(ref, ref[:1], 0)
        if val is None:
            self.skipTest(info["reason"])
        self.assertEqual((val, info["miss_s"]), (.5, 3))
        self.assertEqual(bench.der_from_segments(ref, [], 0)[0], 1)

    def test_missing_metric_is_reported(self):
        ref = self.root / "x.wav.ref.json"
        ref.write_text(json.dumps({"speakers":[row(0,"甲")]}), encoding="utf-8")
        pred = self.root / "pred.json"
        pred.write_text(json.dumps({"lines":[row(0,"甲")]}), encoding="utf-8")
        with patch.object(bench, "der_from_segments", return_value=(None, {"reason":"缺少依赖"})):
            result = bench.evaluate_one(None, ref, hyp_path=pred)
        self.assertFalse(result["verified"])
        self.assertEqual(result["cpwer"], 0)
        self.assertEqual(result["missing"]["der"], "缺少依赖")
        self.assertNotIn("der", result)

    def test_aggregate_and_missing(self):
        agg = bench.aggregate([dict(cer=0, ref_units=9, edits=0), dict(cer=1, ref_units=1, edits=1),
                               dict(error="no prediction")])
        self.assertEqual((agg["cer_mean"], agg["cer_count"], agg["failed"]), (.1, 2, 1))

    def test_fresh_run_and_verified_snapshot(self):
        media = self.root / "input x.wav"
        media.write_bytes(b"fixture")
        ref = self.root / "input x.wav.ref.json"
        ref.write_text('{"text":"文本"}', encoding="utf8")
        self.assertEqual(bench.reference_media(ref), media)
        self.assertEqual(bench.reference_media(self.root / "input x.ref.json"), media)
        (self.root / "转写结果.json").write_text('{"text":"旧结果"}', encoding="utf8")
        fresh = {"text":"文本", "_engine":"qwen", "engine":"Qwen3-ASR-1.7B",
                 "_runtime":{"asr":"inference", "device":"cuda:0"}}
        with patch.object(bench, "run_pipeline", return_value=fresh) as predict:
            self.assertEqual(bench.evaluate_one(media, ref)["cer"], 0)
            predict.assert_called_once()
        self.assertEqual(bench.evaluate_one(media, ref, run=False)["cer"], 0)
        stored = bench.prediction_path(media, bench.prediction_key(media, []))
        stored.write_text(stored.read_text(encoding="utf8").replace("文本","被替换"), encoding="utf8")
        self.assertIn("校验失败", bench.evaluate_one(media, ref, run=False)["error"])
        self.assertIn("error", bench.evaluate_one(media, ref, run=False, extra_args=["--asr-engine", "cloud"]))
        media.write_bytes(b"replaced")
        self.assertIn("error", bench.evaluate_one(media, ref, run=False))
        with patch.object(sys, "argv", ["bench", str(self.root), "--strict", "--no-run"]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bench.main(), 1)

    def test_engine_and_source_check(self):
        with patch.dict(os.environ, ASR_ENGINE="cloud"):
            self.assertEqual(bench.engine_args([]), ("qwen", []))
        with self.assertRaises(ValueError):
            bench.check_prediction({"_engine":"qwen", "engine":"qwen-audio-model",
                                    "_runtime":{"asr":"inference","device":"cuda:0"}}, "qwen")
        payload = {"success":True, "items":[{"source":"wrong.wav","runtime":{"asr":"inference","device":"cuda:0"}}],
                   "gpu_check":{"device":"cuda:0"}, "options":{"engine":"qwen"}, "transcript":{"text":"old"}}
        with patch.object(bench.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=json.dumps(payload))):
            with self.assertRaises(ValueError):
                bench.run_pipeline(self.root / "test.wav", [])

    def test_comparable_reports(self):
        def report(audio, ref):
            row = {"sha256":audio, "reference_sha256":ref, "cer":0}
            return {"results":[row], "summary":{"cer_mean":0}}
        original = report("input","transcript")
        self.assertEqual(bench.compare(original, original)[0]["delta"], 0)
        for other in (report("other","transcript"),report("input","corrected")):
            with self.assertRaises(ValueError):
                bench.compare(original,other)

    def test_ambiguous_media(self):
        bare = self.root / "sample.ref.json"
        for suffix in (".wav", ".mp3"):
            (self.root / ("sample"+suffix)).touch()
        self.assertIsNone(bench.reference_media(bare))
        self.assertEqual(bench.reference_media(self.root / "sample.mp3.ref.json"),
                         self.root / "sample.mp3")


class Batch(LocalCases):
    def test_exact_selection(self):
        first, second = self.root / "甲.wav", self.root / "乙.wav"
        for path in (first, second, self.root / "未选.wav"):
            path.touch()
        with patch.object(meeting_launcher.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(meeting_launcher.main([first, second, first]), 0)
            self.assertEqual(run.call_count, 1)
            args = run.call_args.args[0]
            self.assertEqual(args[2:5], [str(first), "--also-file", str(second)])
            self.assertNotIn(str(self.root / "未选.wav"), args)

    def test_bad_first_file_continues(self):
        good = self.root / "valid.wav"
        good.touch()
        argv = ["pipe", str(self.root / "missing.wav"), "--also-file", str(good), "--meeting",
                "--docx-only", "--diarize-engine", "campp", "--no-separate", "--asr-engine", "qwen"]
        with patch.dict(os.environ, AV2M_REQUIRE_GPU="0"), patch.object(sys, "argv", argv), \
                patch("docx_delivery.deliver", return_value=[self.root/"稿件.docx"]) as deliver, \
                patch.object(pipe, "warn_low_vram"):
            self.assertEqual(pipe.main(), 1)
            deliver.assert_called_once()


class Overlap(unittest.TestCase):
    def setUp(self):
        self.phrase = "今天讨论采购材料的交付安排"
        self.lines = [row(0, self.phrase+"。"), row(1, self.phrase[:4]+"，"+self.phrase[4:]+"。")]
        self.align = {i:dict(tokens=list(self.phrase), ts=[[j*150, j*150+140] for j in range(len(self.phrase))])
                      for i in range(2)}
        self.intervals = [(0, 3000)]

    def test_mapping_and_chunk_boundary(self):
        turn = SimpleNamespace(start=0, end=1)
        track = SimpleNamespace(itertracks=lambda **kwargs:[(turn, None, "s")])
        dia = SimpleNamespace(exclusive_speaker_diarization=track)
        self.assertEqual(exclusive_chunk(dia, {"s":"G0"}, 900, 1100), [(1100, 1900, "G0")])
        self.assertEqual(exclusive_chunk(None, {}, 0, 0), [])

    def test_votes_and_alignment(self):
        self.assertEqual(candidates(self.lines, self.intervals), [0,1])
        self.assertFalse(review(self.lines, self.intervals, [(0,3000,0)], self.align))
        self.lines.extend([row(0,"准时到场。",4000,5500),row(1,"联系供应商。",7000,9000)])
        self.assertEqual(review(self.lines,self.intervals,[(0,3000,0)],self.align), {1:""})
        self.assertEqual(review(self.lines,self.intervals,[(0,3000,1)],self.align), {0:""})
        self.assertFalse(review(self.lines,self.intervals,[(0,800,0),(800,3000,1)],self.align))
        self.assertFalse(review(self.lines,[],[(0,3000,0)],self.align))
        self.assertFalse(review(self.lines,self.intervals,[(0,3000,0)],{}))
        self.align[0]["ts"][3] = [300,500]
        self.assertFalse(review(self.lines,self.intervals,[(0,3000,0)],self.align))

    def test_overlap_with_short_reply(self):
        # 有独立发言证据时才能去除整条串音。短插话和反对意见不能随之消失。
        ref = [self.lines[0], row(1, "暂缓", 590, 990), row(1, "我反对。", 1000, 1600)]
        lines = ref[:1] + [self.lines[1]] + ref[1:]
        edits = review(lines, self.intervals, [(0,3000,0)], self.align)
        self.assertEqual(edits, {1:""})
        output = [dict(r, text=edits.get(i,r["text"])) for i,r in enumerate(lines)]
        before, after = [bench.overlap_metrics(ref, rows) for rows in (lines, output)]
        self.assertEqual((before["short_recall"],after["short_recall"]), (1,1))
        self.assertGreater(before["duplicate_units"], after["duplicate_units"])
        self.assertGreater(before["cpwer"], after["cpwer"])
        self.assertEqual(after["cpwer"], 0)

    def test_shared_word_intervals(self):
        basic = [[k*500, k*500+300] for k in range(5)]
        for drift, count, wanted in [(180,1,True),(180,2,False),(260,1,False)]:
            shifted = [[s+drift,e+drift] for s,e in basic[:count]] + basic[count:]
            self.assertEqual(_coincident(basic,shifted),wanted)
        self.assertFalse(_coincident([[0,100]],[[100,180]]))

    def test_protect_short_and_objections(self):
        for phrase in ("我反对今天讨论的采购安排", "绝对不行", "否决本次材料采购计划"):
            lines = [row(i,phrase) for i in range(2)] + [row(1,"好。",3500,4000)]
            stamps = {i:dict(tokens=list(phrase), ts=self.align[i]["ts"][:len(phrase)]) for i in range(2)}
            self.assertFalse(review(lines,self.intervals,[(0,3000,0)],stamps))
        ref = [row(0,self.phrase), row(1,"不行", 500,900)]
        self.assertEqual(bench.overlap_metrics(ref,ref)["short_recall"],1)
        self.assertEqual(bench.overlap_metrics(ref,ref[:1])["short_recall"],0)


if __name__ == "__main__":
    unittest.main()
