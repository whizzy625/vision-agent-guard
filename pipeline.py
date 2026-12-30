from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent_dispatcher import AgentDispatchResult, GuardDispatcherAgent, GuardToolbox, HybridSOPRetriever
from config import Settings, load_settings
from perception import ArcFaceRecognizer, Detection, DualThresholdRouter, RecognitionMatch, RouteDecision, YOLODetector
from perception.detector import compute_iou
import numpy as np
from run_logger import log_frame_run, new_run_id
from vlm_verifier import VLMVerdict, VLMVerifier


def deduplicate_same_face_targets(targets: List["TargetAnalysis"], face_iou_threshold: float = 0.45) -> List["TargetAnalysis"]:
    """Merge split YOLO person boxes that resolve to the exact same physical face.

    Keeps the candidate with the highest ArcFace similarity (or detector score if tied/no face),
    preventing a single raised-arms portrait from being counted multiple times or triggering redundant VLM calls.
    """
    if len(targets) <= 1:
        return targets

    # Prefer highest face similarity first, then detector confidence
    ranked = sorted(
        targets,
        key=lambda ta: (
            1 if ta.match.face_detected else 0,
            ta.match.similarity,
            ta.detection.score,
        ),
        reverse=True,
    )
    kept: List["TargetAnalysis"] = []
    for cand in ranked:
        fb = cand.match.face_bbox
        if fb is not None:
            is_dup = False
            for prev in kept:
                pfb = prev.match.face_bbox
                if pfb is None:
                    continue
                iou = float(compute_iou(fb, np.array([pfb], dtype=np.float32))[0])
                if iou >= face_iou_threshold:
                    is_dup = True
                    break
            if is_dup:
                continue
        kept.append(cand)
    return kept


@dataclass
class TargetAnalysis:
    detection: Detection
    match: RecognitionMatch
    route: RouteDecision
    vlm_verdict: Optional[VLMVerdict] = None
    vlm_attempts: int = 0
    dispatch: Optional[AgentDispatchResult] = None
    vlm_latency_ms: float = 0.0
    agent_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detection": self.detection.to_dict(),
            "recognition": self.match.to_dict(),
            "route": self.route.to_dict(),
            "vlm_verdict": self.vlm_verdict.model_dump() if self.vlm_verdict else None,
            "vlm_attempts": self.vlm_attempts,
            "dispatch": self.dispatch.to_dict() if self.dispatch else None,
            "vlm_latency_ms": round(self.vlm_latency_ms, 2),
            "agent_latency_ms": round(self.agent_latency_ms, 2),
        }


@dataclass
class FrameAnalysisResult:
    image_path: str
    zone_id: str
    mode: str  # "real" | "mock"
    targets: List[TargetAnalysis] = field(default_factory=list)
    active_thresholds: Dict[str, float] = field(default_factory=dict)
    vlm_calls_made: int = 0
    cv_latency_ms: float = 0.0
    vlm_latency_ms: float = 0.0
    agent_latency_ms: float = 0.0
    total_latency_ms: float = 0.0

    @property
    def triggered_vlm(self) -> bool:
        return any(t.route.needs_vlm for t in self.targets)

    @property
    def final_alert_raised(self) -> bool:
        return any(
            t.dispatch is not None and not t.dispatch.suppressed
            for t in self.targets
        )

    @property
    def pure_cv_alert_raised(self) -> bool:
        # Baseline traditional CV raises an alert whenever similarity < pass_threshold or blacklist hit
        return any(t.route.needs_vlm for t in self.targets)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_path": self.image_path,
            "zone_id": self.zone_id,
            "active_thresholds": self.active_thresholds,
            "mode": self.mode,
            "triggered_vlm": self.triggered_vlm,
            "vlm_calls_made": self.vlm_calls_made,
            "pure_cv_alert_raised": self.pure_cv_alert_raised,
            "final_alert_raised": self.final_alert_raised,
            "cv_latency_ms": round(self.cv_latency_ms, 2),
            "vlm_latency_ms": round(self.vlm_latency_ms, 2),
            "agent_latency_ms": round(self.agent_latency_ms, 2),
            "total_latency_ms": round(self.total_latency_ms, 2),
            "targets": [t.to_dict() for t in self.targets],
        }


class VisionAgentGuardPipeline:
    """End-to-end pipeline: YOLOv8+Soft-NMS -> ArcFace+FAISS -> Dual-Threshold Router -> VLM -> RAG+Agent."""

    def __init__(self, settings: Optional[Settings] = None, force_mock: bool = False) -> None:
        self.settings = settings or load_settings()
        self.mock_mode = force_mock or self.settings.mock_mode or not self.settings.has_api_key

        self.detector = YOLODetector(
            model_path=self.settings.yolo_model_path,
            conf_threshold=self.settings.yolo_conf_threshold,
            iou_threshold=self.settings.soft_nms_iou_threshold,
            sigma=self.settings.soft_nms_sigma,
            score_threshold=self.settings.soft_nms_score_threshold,
            mock_mode=self.mock_mode,
        )
        self.recognizer = ArcFaceRecognizer(
            gallery_dir=self.settings.gallery_dir,
            mock_mode=self.mock_mode,
        )
        self.router = DualThresholdRouter(
            pass_threshold=self.settings.whitelist_pass_threshold,
            low_threshold=self.settings.gray_zone_low_threshold,
        )
        self.verifier = VLMVerifier(
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            model=self.settings.vlm_model,
            mock_mode=self.mock_mode,
            log_dir=self.settings.logs_dir if (self.settings.enable_run_logs and not self.mock_mode) else None,
        )
        self.retriever = HybridSOPRetriever(
            sop_path=self.settings.sop_path,
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            embedding_model=self.settings.embedding_model,
            use_remote_embeddings=self.settings.use_remote_embeddings and not self.mock_mode,
        )
        self.toolbox = GuardToolbox(
            db_path=self.settings.db_path,
            retriever=self.retriever,
            dedup_window_minutes=self.settings.alert_dedup_window_minutes,
        )
        self.agent = GuardDispatcherAgent(
            toolbox=self.toolbox,
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            model=self.settings.llm_model,
            mock_mode=self.mock_mode,
        )

    def analyze_image(
        self,
        image_path: str | Path,
        zone_id: str = "exhibition_hall",
        non_working_hours: Optional[bool] = None,
        save_log: bool = True,
        run_id: Optional[str] = None,
        snapshot_path: Optional[str] = None,
    ) -> FrameAnalysisResult:
        t0 = time.perf_counter()
        off_hours = self.settings.non_working_hours if non_working_hours is None else non_working_hours

        detections = self.detector.detect(image_path)
        t_cv_end = time.perf_counter()
        cv_ms = (t_cv_end - t0) * 1000.0

        targets: List[TargetAnalysis] = []
        low_thr, pass_thr = self.settings.get_zone_thresholds(zone_id)
        for det in detections:
            t_rec = time.perf_counter()
            match = self.recognizer.recognize(image_path, det)
            route = self.router.route(
                match,
                non_working_hours=off_hours,
                low_threshold=low_thr,
                pass_threshold=pass_thr,
            )
            cv_ms += (time.perf_counter() - t_rec) * 1000.0
            targets.append(TargetAnalysis(detection=det, match=match, route=route))

        # Deduplicate split person boxes pointing to the same physical face before calling VLM
        targets = deduplicate_same_face_targets(targets)
        routed_items: List[Tuple[int, Detection, RecognitionMatch, RouteDecision]] = [
            (idx, ta.detection, ta.match, ta.route)
            for idx, ta in enumerate(targets, start=1)
            if ta.route.needs_vlm
        ]

        # Batch multi-box VLM verification: N routed people -> 1 numbered-box API call!
        # Single gray-zone / blacklist match also passes its enrolled gallery portrait for 1-to-1 comparison.
        vlm_ms = 0.0
        vlm_calls = 0
        if routed_items:
            ref_paths: Dict[int, Path] = {}
            for tid, _, match, route in routed_items:
                if route.bucket in {"gray_zone", "blacklist_hit"}:
                    ref_p = self.recognizer.get_reference_path(match.identity, match.is_blacklist)
                    if ref_p is not None:
                        ref_paths[tid] = ref_p
            t_vlm = time.perf_counter()
            verdicts, vlm_calls = self.verifier.verify_batch(
                image_path, routed_items, zone_id, reference_paths=ref_paths
            )
            vlm_ms = (time.perf_counter() - t_vlm) * 1000.0
            per_target_vlm_ms = vlm_ms / len(routed_items)
            for tid, _, _, _ in routed_items:
                ta = targets[tid - 1]
                ta.vlm_verdict = verdicts[tid]
                ta.vlm_attempts = vlm_calls
                ta.vlm_latency_ms = per_target_vlm_ms

        # Concurrent Agent dispatch across routed targets (thread-safe SQLite lock merges storms cleanly)
        agent_ms = 0.0
        if routed_items:
            t_agent = time.perf_counter()

            is_restricted = self.settings.is_restricted_zone(zone_id)

            def _dispatch_one(tid: int) -> Tuple[int, AgentDispatchResult, float]:
                ta = targets[tid - 1]
                assert ta.vlm_verdict is not None
                t0_one = time.perf_counter()
                res = self.agent.handle(
                    zone_id,
                    ta.vlm_verdict,
                    is_restricted_zone=is_restricted,
                    non_working_hours=off_hours,
                )
                return tid, res, (time.perf_counter() - t0_one) * 1000.0

            if len(routed_items) == 1:
                tid, res, one_ms = _dispatch_one(routed_items[0][0])
                targets[tid - 1].dispatch = res
                targets[tid - 1].agent_latency_ms = one_ms
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(routed_items))) as pool:
                    for tid, res, one_ms in pool.map(lambda it: _dispatch_one(it[0]), routed_items):
                        targets[tid - 1].dispatch = res
                        targets[tid - 1].agent_latency_ms = one_ms
            agent_ms = (time.perf_counter() - t_agent) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        result = FrameAnalysisResult(
            image_path=str(image_path),
            zone_id=zone_id,
            mode="mock" if self.mock_mode else "real",
            targets=targets,
            active_thresholds={"low": low_thr, "pass": pass_thr},
            vlm_calls_made=vlm_calls,
            cv_latency_ms=cv_ms,
            vlm_latency_ms=vlm_ms,
            agent_latency_ms=agent_ms,
            total_latency_ms=total_ms,
        )
        if save_log and self.settings.enable_run_logs:
            log_frame_run(
                result.to_dict(),
                log_dir=self.settings.logs_dir,
                run_id=run_id or new_run_id(),
                snapshot_path=snapshot_path,
            )
        return result
