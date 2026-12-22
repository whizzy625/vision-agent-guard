from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

FalsePositiveReason = Literal[
    "none",
    "poster_or_screen",
    "reflection",
    "outside_zone",
    "mask_or_occlusion",
    "low_light_backlight",
]

RiskLevel = Literal["low", "medium", "high"]


class VLMVerdict(BaseModel):
    """Structured anti-hallucination schema for VLM semantic verification."""

    is_valid_alert: bool = Field(
        ...,
        description="True only if this is a real security anomaly requiring follow-up; False for normal pass or false positive.",
    )
    false_positive_reason: FalsePositiveReason = Field(
        default="none",
        description="Specific reason when suppressing a false alarm; 'none' for valid alerts.",
    )
    event_type: str = Field(
        default="unknown",
        description="Canonical event tag mapped to SOP clauses (e.g., unauthorized_intrusion, blacklist_hit, loitering, mask_or_occlusion, poster_or_screen).",
    )
    scene_description: str = Field(
        ...,
        min_length=2,
        description="Concise factual description of the person, posture, occlusion, lighting, and surrounding context.",
    )
    risk_level: RiskLevel = Field(default="low", description="Assessed security risk level.")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0, description="Self-reported verification confidence.")

    @property
    def is_false_alarm(self) -> bool:
        return not self.is_valid_alert


_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(raw_text: str) -> str:
    """Extract the first JSON object from model output, stripping markdown code fences."""
    text = (raw_text or "").strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def parse_vlm_verdict(raw_text: str) -> VLMVerdict:
    """Parse and validate raw VLM text into a typed VLMVerdict."""
    json_str = extract_json_object(raw_text)
    data = json.loads(json_str)
    # Normalize minor key variations if a model slightly drifts
    if "is_false_alarm" in data and "is_valid_alert" not in data:
        data["is_valid_alert"] = not bool(data.pop("is_false_alarm"))
    if "reason" in data and "scene_description" not in data:
        data["scene_description"] = str(data.pop("reason"))
    return VLMVerdict.model_validate(data)
