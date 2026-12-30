from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent_dispatcher import GuardToolbox, HybridSOPRetriever
from config import Settings
from perception import Detection, DualThresholdRouter, RecognitionMatch, RouteAction, soft_nms
from pipeline import TargetAnalysis, VisionAgentGuardPipeline, deduplicate_same_face_targets
from vlm_verifier import encode_dual_images, encode_numbered_scene, encode_reference_image, parse_batch_verdicts, parse_vlm_verdict


class TestSoftNMS(unittest.TestCase):
    def test_gaussian_soft_nms_decays_instead_of_dropping_immediately(self) -> None:
        d1 = Detection(bbox=(10, 10, 110, 110), score=0.95, label="person")
        d2 = Detection(bbox=(20, 10, 120, 110), score=0.80, label="person")  # heavy overlap
        d3 = Detection(bbox=(300, 300, 400, 400), score=0.70, label="person")  # separate
        kept = soft_nms([d1, d2, d3], iou_threshold=0.5, sigma=0.5, score_threshold=0.2, method="gaussian")
        self.assertEqual(len(kept), 3)
        self.assertEqual(kept[0].bbox, d1.bbox)
        # d2 should still be kept with decayed score < original 0.80
        d2_kept = next(d for d in kept if d.bbox == d2.bbox)
        self.assertLess(d2_kept.score, 0.80)


class TestDualThresholdRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.router = DualThresholdRouter(pass_threshold=0.75, low_threshold=0.40)

    def test_whitelist_high_bypasses_vlm(self) -> None:
        decision = self.router.route(RecognitionMatch(identity="alice", similarity=0.82))
        self.assertEqual(decision.action, RouteAction.DIRECT_PASS)
        self.assertEqual(decision.bucket, "whitelist_high")

    def test_gray_zone_routes_to_vlm(self) -> None:
        decision = self.router.route(RecognitionMatch(identity="alice", similarity=0.55))
        self.assertEqual(decision.action, RouteAction.ROUTE_TO_VLM)
        self.assertEqual(decision.bucket, "gray_zone")

    def test_stranger_and_off_hours_buckets(self) -> None:
        d1 = self.router.route(RecognitionMatch(identity="unknown", similarity=0.20), non_working_hours=False)
        self.assertEqual(d1.bucket, "stranger_low")
        d2 = self.router.route(RecognitionMatch(identity="unknown", similarity=0.20), non_working_hours=True)
        self.assertEqual(d2.bucket, "off_hours_unverified")

    def test_blacklist_and_no_face(self) -> None:
        b = self.router.route(RecognitionMatch(identity="suspect", similarity=0.60, is_blacklist=True))
        self.assertEqual(b.bucket, "blacklist_hit")
        nf = self.router.route(RecognitionMatch(identity="unknown", similarity=0.0, face_detected=False))
        self.assertEqual(nf.bucket, "no_face")

    def test_invalid_thresholds_raise(self) -> None:
        with self.assertRaises(ValueError):
            DualThresholdRouter(pass_threshold=0.4, low_threshold=0.7)

    def test_per_zone_threshold_override(self) -> None:
        # Same borderline employee score (0.68): pass in low-risk hall, verify in high-risk server corridor
        match = RecognitionMatch(identity="alice", similarity=0.68)
        hall = self.router.route(match, low_threshold=0.35, pass_threshold=0.65)
        corridor = self.router.route(match, low_threshold=0.45, pass_threshold=0.80)
        self.assertEqual(hall.action, RouteAction.DIRECT_PASS)
        self.assertEqual(corridor.action, RouteAction.ROUTE_TO_VLM)
        self.assertEqual(corridor.bucket, "gray_zone")


class TestVLMVerifierSchemas(unittest.TestCase):
    def test_parse_markdown_fenced_json(self) -> None:
        raw = """下面是分析结果：
```json
{
  "is_valid_alert": false,
  "false_positive_reason": "poster_or_screen",
  "event_type": "poster_or_screen",
  "scene_description": "目标位于展厅宣传海报中",
  "risk_level": "low",
  "confidence": 0.92
}
```"""
        verdict = parse_vlm_verdict(raw)
        self.assertFalse(verdict.is_valid_alert)
        self.assertTrue(verdict.is_false_alarm)
        self.assertEqual(verdict.false_positive_reason, "poster_or_screen")

    def test_normalizes_legacy_keys(self) -> None:
        raw = json.dumps({"is_false_alarm": True, "reason": "佩戴口罩", "risk_level": "low"})
        verdict = parse_vlm_verdict(raw)
        self.assertFalse(verdict.is_valid_alert)
        self.assertEqual(verdict.scene_description, "佩戴口罩")

    def test_encode_dual_images_returns_valid_b64(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "test.jpg"
            Image.new("RGB", (400, 300), color=(90, 120, 150)).save(img_path)
            full_b64, crop_b64 = encode_dual_images(img_path, Detection(bbox=(50, 40, 220, 260), score=0.9))
            ref_b64 = encode_reference_image(img_path)
            self.assertGreater(len(full_b64), 100)
            self.assertGreater(len(crop_b64), 100)
            self.assertGreater(len(ref_b64), 100)

    def test_numbered_scene_and_batch_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "group.jpg"
            Image.new("RGB", (640, 480), color=(60, 80, 100)).save(img_path)
            b64 = encode_numbered_scene(
                img_path,
                [(1, Detection(bbox=(20, 40, 180, 320), score=0.9)), (2, Detection(bbox=(260, 50, 420, 330), score=0.88))],
            )
            self.assertGreater(len(b64), 100)

        raw = """```json
{"results": [
  {"target_id": 1, "is_valid_alert": false, "false_positive_reason": "mask_or_occlusion", "event_type": "mask_or_occlusion", "scene_description": "戴口罩员工", "risk_level": "low", "confidence": 0.9},
  {"target_id": 2, "is_valid_alert": true, "false_positive_reason": "none", "event_type": "unauthorized_intrusion", "scene_description": "陌生人进入", "risk_level": "high", "confidence": 0.87}
]}
```"""
        parsed = parse_batch_verdicts(raw)
        self.assertEqual(set(parsed.keys()), {1, 2})
        self.assertFalse(parsed[1].is_valid_alert)
        self.assertTrue(parsed[2].is_valid_alert)


class TestRAGAndToolbox(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.sop_path = PROJECT_ROOT / "data" / "sop_docs" / "security_sop.md"
        self.retriever = HybridSOPRetriever(self.sop_path, use_remote_embeddings=False)
        self.toolbox = GuardToolbox(Path(self.tmp.name) / "guard.db", self.retriever, dedup_window_minutes=30)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_hybrid_rag_matches_expected_clauses(self) -> None:
        h1 = self.retriever.retrieve("poster_or_screen 宣传海报 屏幕翻拍 误报拦截")
        self.assertEqual(h1[0]["clause_id"], "SOP-01")
        h1b = self.retriever.retrieve("mask_or_occlusion 佩戴口罩 白名单放行")
        self.assertEqual(h1b[0]["clause_id"], "SOP-01")
        h2 = self.retriever.retrieve("unclear_or_occluded 捂脸 蒙面 身份存疑 核查")
        self.assertEqual(h2[0]["clause_id"], "SOP-02")
        h3 = self.retriever.retrieve("unauthorized_intrusion 未授权陌生人 受控区域")
        self.assertEqual(h3[0]["clause_id"], "SOP-03")
        h4 = self.retriever.retrieve("blacklist_hit 黑名单重点人员命中")
        self.assertEqual(h4[0]["clause_id"], "SOP-04")

    def test_alert_storm_detection_and_work_order_merging(self) -> None:
        for i in range(4):
            self.toolbox.record_alert("server_corridor", "unauthorized_intrusion", "high", True, f"alert {i}")
        recent = self.toolbox.query_recent_alerts("server_corridor", minutes=30)
        self.assertTrue(recent["alert_storm_detected"])
        self.assertEqual(recent["recent_valid_alert_count"], 4)

        wo1 = self.toolbox.dispatch_work_order("P1", "server_corridor", "unauthorized_intrusion", "first", "SOP-03", ["go"])
        self.assertFalse(wo1["merged"])
        last = wo1
        for i in range(4):
            last = self.toolbox.dispatch_work_order("P1", "server_corridor", "unauthorized_intrusion", f"repeat {i}", "SOP-03", ["go"])
        self.assertTrue(last["merged"])
        self.assertTrue(last["alert_storm"])
        self.assertEqual(last["ticket_id"], wo1["ticket_id"])
        self.assertEqual(last["alert_count"], 5)
        self.assertEqual(last["level"], "P0")  # escalated from P1 to P0 at count >= 5
        self.assertEqual(last["sop_clause"], "SOP-04")  # 1-to-1 mapping: P0 -> SOP-04

        # Guardrail: P2 work order always maps strictly to SOP-02 (never SOP-01)
        wo_fix = self.toolbox.dispatch_work_order("P2", "north_gate", "unclear_or_occluded", "hand covering eyes", "SOP-01", ["verify"])
        self.assertEqual(wo_fix["sop_clause"], "SOP-02")


class TestEndToEndPipelineMock(unittest.TestCase):
    def test_pipeline_routing_and_suppression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            settings = Settings(db_path=tmp_dir / "guard.db", logs_dir=tmp_dir / "logs", mock_mode=True)
            pipe = VisionAgentGuardPipeline(settings=settings, force_mock=True)

            normal_img = tmp_dir / "normal_01.jpg"
            mask_img = tmp_dir / "hard_mask_01.jpg"
            poster_img = tmp_dir / "poster_01.jpg"
            stranger_img = tmp_dir / "stranger_01.jpg"
            for p in (normal_img, mask_img, poster_img, stranger_img):
                Image.new("RGB", (320, 240), color=(60, 80, 100)).save(p)

            r_normal = pipe.analyze_image(normal_img, zone_id="exhibition_hall")
            self.assertFalse(r_normal.triggered_vlm)
            self.assertFalse(r_normal.final_alert_raised)

            # Live mock enrollment records reference path for 1-to-1 lookup
            ok, _ = pipe.recognizer.enroll_image(normal_img, "demo_user", is_blacklist=False)
            self.assertTrue(ok)
            self.assertIsNotNone(pipe.recognizer.get_reference_path("demo_user", False))

            r_mask = pipe.analyze_image(mask_img, zone_id="exhibition_hall")
            self.assertTrue(r_mask.triggered_vlm)
            self.assertFalse(r_mask.final_alert_raised)
            self.assertTrue(r_mask.targets[0].dispatch.suppressed)

            r_poster = pipe.analyze_image(poster_img, zone_id="exhibition_hall")
            self.assertTrue(r_poster.triggered_vlm)
            self.assertFalse(r_poster.final_alert_raised)
            self.assertEqual(r_poster.targets[0].vlm_verdict.false_positive_reason, "poster_or_screen")

            r_stranger_open = pipe.analyze_image(stranger_img, zone_id="north_gate", non_working_hours=False)
            self.assertTrue(r_stranger_open.triggered_vlm)
            self.assertFalse(r_stranger_open.final_alert_raised)
            self.assertTrue(r_stranger_open.targets[0].dispatch.suppressed)

            r_stranger_after_hours = pipe.analyze_image(stranger_img, zone_id="north_gate", non_working_hours=True)
            self.assertTrue(r_stranger_after_hours.final_alert_raised)
            self.assertEqual(r_stranger_after_hours.targets[0].dispatch.work_order["level"], "P2")
            self.assertEqual(r_stranger_after_hours.targets[0].dispatch.work_order["sop_clause"], "SOP-02")

            r_stranger = pipe.analyze_image(stranger_img, zone_id="server_corridor")
            self.assertTrue(r_stranger.triggered_vlm)
            self.assertTrue(r_stranger.final_alert_raised)
            self.assertEqual(r_stranger.vlm_calls_made, 1)
            self.assertEqual(r_stranger.targets[0].dispatch.work_order["level"], "P1")
            self.assertEqual(r_stranger.targets[0].dispatch.work_order["sop_clause"], "SOP-03")

            stats = pipe.toolbox.get_stats()
            self.assertEqual(stats["total_alerts"], 5)
            self.assertEqual(stats["suppressed_false_positives"], 2)
            self.assertEqual(stats["valid_alerts"], 3)
            self.assertEqual(stats["total_tickets"], 2)

            # Verify EVERY frame (including direct_pass!) was written to logs/runs.jsonl
            log_file = tmp_dir / "logs" / "runs.jsonl"
            self.assertTrue(log_file.exists())
            log_lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(log_lines), 6)
            self.assertFalse(log_lines[0]["triggered_vlm"])  # direct_pass recorded!
            self.assertEqual(log_lines[0]["targets"][0]["route"]["bucket"], "whitelist_high")

    def test_deduplicate_same_face_targets_keeps_best_match(self) -> None:
        r = DualThresholdRouter()
        t_left = TargetAnalysis(
            detection=Detection(bbox=(1, 8, 122, 247), score=0.65),
            match=RecognitionMatch("schroeder", 0.67, face_bbox=(60, 50, 175, 200)),
            route=r.route(RecognitionMatch("schroeder", 0.67)),
        )
        t_center = TargetAnalysis(
            detection=Detection(bbox=(63, 38, 205, 244), score=0.48),
            match=RecognitionMatch("schroeder", 0.79, face_bbox=(62, 52, 177, 202)),
            route=r.route(RecognitionMatch("schroeder", 0.79)),
        )
        t_other = TargetAnalysis(
            detection=Detection(bbox=(300, 40, 420, 240), score=0.80),
            match=RecognitionMatch("stranger", 0.12, face_bbox=(320, 55, 390, 150)),
            route=r.route(RecognitionMatch("stranger", 0.12)),
        )
        out = deduplicate_same_face_targets([t_left, t_center, t_other])
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0].match.similarity, 0.79, places=2)
        self.assertEqual(out[1].match.identity, "stranger")


if __name__ == "__main__":
    unittest.main()
