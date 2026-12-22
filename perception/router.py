from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .recognizer import RecognitionMatch


class RouteAction(str, Enum):
    DIRECT_PASS = "direct_pass"
    ROUTE_TO_VLM = "route_to_vlm"


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision produced by the small-model fast-screening layer."""

    action: RouteAction
    reason: str
    bucket: str  # whitelist_high | gray_zone | stranger_low | blacklist_hit | off_hours_unverified | no_face

    @property
    def needs_vlm(self) -> bool:
        return self.action == RouteAction.ROUTE_TO_VLM

    def to_dict(self) -> dict:
        return {
            "action": self.action.value,
            "reason": self.reason,
            "bucket": self.bucket,
            "needs_vlm": self.needs_vlm,
        }


class DualThresholdRouter:
    """Routes normal high-confidence whitelist frames away from the VLM to save latency & cost."""

    def __init__(self, pass_threshold: float = 0.75, low_threshold: float = 0.40) -> None:
        if not (0.0 <= low_threshold < pass_threshold <= 1.0):
            raise ValueError(
                f"Invalid thresholds: require 0 <= low ({low_threshold}) < pass ({pass_threshold}) <= 1"
            )
        self.pass_threshold = pass_threshold
        self.low_threshold = low_threshold

    def route(
        self,
        match: RecognitionMatch,
        non_working_hours: bool = False,
        low_threshold: float | None = None,
        pass_threshold: float | None = None,
    ) -> RouteDecision:
        low_thr = self.low_threshold if low_threshold is None else low_threshold
        pass_thr = self.pass_threshold if pass_threshold is None else pass_threshold
        if not (0.0 <= low_thr < pass_thr <= 1.0):
            raise ValueError(f"Invalid zone thresholds: require 0 <= low ({low_thr}) < pass ({pass_thr}) <= 1")

        if match.is_blacklist and match.similarity >= low_thr:
            return RouteDecision(
                action=RouteAction.ROUTE_TO_VLM,
                bucket="blacklist_hit",
                reason=f"Blacklist hit ({match.identity}, sim={match.similarity:.3f}); verify anti-spoof with VLM.",
            )

        if not match.face_detected:
            return RouteDecision(
                action=RouteAction.ROUTE_TO_VLM,
                bucket="no_face",
                reason="Person detected without clear face embedding; send full scene to VLM.",
            )

        if match.similarity >= pass_thr:
            return RouteDecision(
                action=RouteAction.DIRECT_PASS,
                bucket="whitelist_high",
                reason=f"High-confidence whitelist match ({match.identity}, sim={match.similarity:.3f} >= {pass_thr:.2f}).",
            )

        if match.similarity >= low_thr:
            return RouteDecision(
                action=RouteAction.ROUTE_TO_VLM,
                bucket="gray_zone",
                reason=(
                    f"Low-confidence gray zone ({low_thr:.2f} <= sim={match.similarity:.3f} "
                    f"< {pass_thr:.2f}); verify identity and occlusion/light/poster with VLM."
                ),
            )

        if non_working_hours:
            return RouteDecision(
                action=RouteAction.ROUTE_TO_VLM,
                bucket="off_hours_unverified",
                reason=f"Unregistered person during non-working hours (sim={match.similarity:.3f} < {low_thr:.2f}).",
            )

        return RouteDecision(
            action=RouteAction.ROUTE_TO_VLM,
            bucket="stranger_low",
            reason=f"Suspected stranger alert (sim={match.similarity:.3f} < {low_thr:.2f}); verify context with VLM.",
        )
