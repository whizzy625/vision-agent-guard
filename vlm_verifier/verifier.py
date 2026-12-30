from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

from perception.detector import Detection
from perception.recognizer import RecognitionMatch
from perception.router import RouteDecision
from run_logger import log_vlm_raw_event

from .schemas import VLMVerdict, extract_json_object, parse_vlm_verdict

SYSTEM_PROMPT = """你是一名部署在商场、展馆与园区非约束安防场景中的多模态视觉复核专家。
你会同时收到两张图片：
1) 完整场景图（红色矩形框标出了小模型待复核的目标区域）
2) 目标局部裁剪图

请严格依据画面事实研判该告警是否为真实安全异常，并将输入图像视为指定监控区域的实时抓拍帧。重点排查以下传统视觉常见误报来源：
- poster_or_screen: 仅当画面中明确可见海报边框、展架边缘、手机/显示器外壳或翻拍摩尔纹时才可判定（切勿仅因照片清晰或背景虚化就把真人误判为海报）
- reflection: 仅当明确可见玻璃幕墙、光滑地面或金属表面中的镜像重影时判定
- outside_zone: 目标位于明确可见的警戒线/围栏外围且无越界行为（若场景无明显警戒线且小模型判定为未登记陌生人进入核心受控区，应保持保守告警）
- mask_or_occlusion: 白名单人员（similarity 处于灰区）因佩戴口罩、帽子、眼镜或手部非恶意遮挡导致相似度偏低
- low_light_backlight: 白名单人员因暗光、强逆光、大角度侧脸或运动模糊导致识别置信度下降

注意：
- 单张静态图片无法判断“徘徊”，请勿输出 loitering。
- 当目标因捂脸、蒙面遮挡眼部等关键五官或背对无正脸导致无法确认身份时，判为 is_valid_alert=true、event_type="unclear_or_occluded"、risk_level="medium"。
- 当小模型判定为未登记陌生人（similarity < low）且目标是清晰可见的真实自然人（非明确海报/屏幕/反光）时，判为 is_valid_alert=true、event_type="unauthorized_intrusion"、risk_level="high"。

输出要求：只返回一段合法 JSON 对象，不要包含任何解释文字或 Markdown 代码块。JSON 字段如下：
{
  "is_valid_alert": true 或 false,
  "false_positive_reason": "none | poster_or_screen | reflection | outside_zone | mask_or_occlusion | low_light_backlight",
  "event_type": "poster_or_screen | reflection | mask_or_occlusion | low_light_backlight | outside_zone | unclear_or_occluded | unauthorized_intrusion | blacklist_hit",
  "scene_description": "客观描述目标姿态、遮挡/光照情况与周围环境",
  "risk_level": "low | medium | high",
  "confidence": 0.0 到 1.0 之间的浮点数
}"""


BATCH_SYSTEM_PROMPT = """你是一名部署在商场、展馆与园区非约束安防场景中的多模态视觉复核专家。
你会收到 1 张完整监控场景图，图上用带编号的红色矩形框（#1, #2, ...）标出了所有待复核的目标区域。

请逐个编号研判每个目标是否为真实安全异常，并将输入图像视为指定监控区域的实时抓拍帧。重点排查以下误报来源：
- poster_or_screen: 仅当明确可见海报边框、展架边缘、手机/显示器外壳或翻拍摩尔纹时才可判定
- reflection: 仅当明确可见玻璃幕墙、光滑地面或金属表面中的镜像重影时判定
- outside_zone: 目标位于明确可见的警戒线/围栏外围且无越界行为
- mask_or_occlusion: 白名单人员（similarity 处于灰区）因佩戴口罩、帽子、眼镜或手部非恶意遮挡导致相似度偏低
- low_light_backlight: 白名单人员因暗光、强逆光、大角度侧脸或运动模糊导致识别置信度下降

注意：
- 单张静态图片无法判断“徘徊”，请勿输出 loitering。
- 当目标因捂脸、背对无正脸或模糊导致无法确认身份时，判为 is_valid_alert=true、event_type="unclear_or_occluded"、risk_level="medium"。
- 当小模型判定为未登记陌生人且目标是清晰可见的真实自然人（非明确海报/屏幕/反光）时，判为 is_valid_alert=true、event_type="unauthorized_intrusion"、risk_level="high"。

输出要求：只返回一段合法 JSON 对象（不要 Markdown 代码块或额外解释），格式如下：
{
  "results": [
    {
      "target_id": 1,
      "is_valid_alert": true 或 false,
      "false_positive_reason": "none | poster_or_screen | reflection | outside_zone | mask_or_occlusion | low_light_backlight",
      "event_type": "poster_or_screen | reflection | mask_or_occlusion | low_light_backlight | outside_zone | unclear_or_occluded | unauthorized_intrusion | blacklist_hit",
      "scene_description": "客观简洁描述该编号目标的姿态、遮挡/光照与环境",
      "risk_level": "low | medium | high",
      "confidence": 0.0 到 1.0
    }
  ]
}"""


def encode_numbered_scene(image_path: str | Path, targets: Sequence[Tuple[int, Detection]]) -> str:
    """Draw numbered red bounding boxes (#1, #2, ...) on one scene image and return base64 JPEG."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        draw = ImageDraw.Draw(rgb)
        stroke = max(3, min(w, h) // 160)
        for tid, det in targets:
            x1, y1, x2, y2 = det.bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, max(x1 + 1, x2)), min(h, max(y1 + 1, y2))
            draw.rectangle([x1, y1, x2, y2], outline=(239, 68, 68), width=stroke)
            tag_text = f"#{tid}"
            tx1, ty1 = x1, max(0, y1 - 24)
            draw.rectangle([tx1, ty1, tx1 + 36, ty1 + 22], fill=(239, 68, 68))
            draw.text((tx1 + 6, ty1 + 4), tag_text, fill=(255, 255, 255))
        return _pil_to_b64_jpeg(rgb)


def parse_batch_verdicts(raw_text: str) -> Dict[int, VLMVerdict]:
    """Parse numbered multi-target VLM JSON output into {target_id: VLMVerdict}."""
    data = json.loads(extract_json_object(raw_text))
    items = data.get("results", data) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("Batch VLM JSON must contain a 'results' list")
    out: Dict[int, VLMVerdict] = {}
    for entry in items:
        if not isinstance(entry, dict) or "target_id" not in entry:
            continue
        tid = int(entry["target_id"])
        clean = {k: v for k, v in entry.items() if k != "target_id"}
        out[tid] = parse_vlm_verdict(json.dumps(clean, ensure_ascii=False))
    return out


def encode_dual_images(image_path: str | Path, detection: Detection) -> Tuple[str, str]:
    """Return base64 JPEG strings for (full scene with red bbox, local target crop)."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        x1, y1, x2, y2 = detection.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, max(x1 + 1, x2)), min(h, max(y1 + 1, y2))

        annotated = rgb.copy()
        draw = ImageDraw.Draw(annotated)
        draw.rectangle([x1, y1, x2, y2], outline=(239, 68, 68), width=max(3, min(w, h) // 160))

        # Slight padding preserves head/mask/zone context in the crop
        pad_x = int((x2 - x1) * 0.15)
        pad_y = int((y2 - y1) * 0.15)
        crop = rgb.crop((max(0, x1 - pad_x), max(0, y1 - pad_y), min(w, x2 + pad_x), min(h, y2 + pad_y)))

        return _pil_to_b64_jpeg(annotated), _pil_to_b64_jpeg(crop)


def encode_reference_image(image_path: str | Path) -> str:
    """Encode an enrolled gallery portrait as base64 JPEG for 1-to-1 VLM identity verification."""
    with Image.open(image_path) as img:
        return _pil_to_b64_jpeg(img.convert("RGB"), max_side=768, quality=85)


def _pil_to_b64_jpeg(image: Image.Image, max_side: int = 1280, quality: int = 85) -> str:
    work = image.copy()
    work.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class VLMVerifier:
    """Dual-image VLM verifier with strict JSON parsing, 1 retry, and safe fallback."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str = "qwen-vl-plus",
        mock_mode: bool = False,
        log_dir: Path | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.mock_mode = mock_mode or not bool(api_key.strip())
        self.log_dir = log_dir
        self._client = None

        if not self.mock_mode:
            from openai import OpenAI  # type: ignore

            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=45.0)

    def verify_batch(
        self,
        image_path: str | Path,
        items: Sequence[Tuple[int, Detection, RecognitionMatch, RouteDecision]],
        zone_id: str,
        reference_paths: Optional[Dict[int, Path]] = None,
    ) -> Tuple[Dict[int, VLMVerdict], int]:
        """Verify multiple routed targets in ONE VLM call using numbered bounding boxes.

        For a single routed gray-zone / blacklist target, delegates to verify() with the
        enrolled reference portrait for 1-to-1 identity comparison.
        Returns ({target_id: VLMVerdict}, api_calls_used).
        """
        if not items:
            return {}, 0
        if len(items) == 1:
            tid, det, match, dec = items[0]
            ref_path = reference_paths.get(tid) if reference_paths else None
            verdict, attempts = self.verify(
                image_path, det, match, dec, zone_id, reference_image_path=ref_path
            )
            return {tid: verdict}, attempts

        if self.mock_mode or self._client is None:
            path = Path(image_path)
            return {tid: self._mock_verify(path, match, dec, zone_id) for tid, _, match, dec in items}, 1

        scene_b64 = encode_numbered_scene(image_path, [(tid, det) for tid, det, _, _ in items])
        summary_lines = [
            f"监控区域: {zone_id}",
            f"待复核目标数: {len(items)}（请严格按编号 #1.. 逐条输出 results）",
        ]
        for tid, _, match, dec in items:
            summary_lines.append(
                f"- #{tid}: identity={match.identity}, similarity={match.similarity:.3f}, "
                f"is_blacklist={match.is_blacklist}, route_bucket={dec.bucket}"
            )
        messages = [
            {"role": "system", "content": BATCH_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "\n".join(summary_lines)},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{scene_b64}"}},
                ],
            },
        ]

        api_calls = 0
        last_error = ""
        parsed: Dict[int, VLMVerdict] = {}
        for _ in range(2):
            api_calls += 1
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=min(1800, 260 * len(items) + 120),
            )
            raw_text = resp.choices[0].message.content or ""
            try:
                parsed = parse_batch_verdicts(raw_text)
                if self.log_dir is not None:
                    log_vlm_raw_event(
                        self.log_dir,
                        {
                            "mode": "batch",
                            "model": self.model,
                            "zone_id": zone_id,
                            "image_path": str(image_path),
                            "target_count": len(items),
                            "attempt": api_calls,
                            "parsed_ok": True,
                            "validation_error": "",
                            "raw_text": raw_text,
                        },
                    )
                break
            except Exception as exc:
                last_error = str(exc)
                if self.log_dir is not None:
                    log_vlm_raw_event(
                        self.log_dir,
                        {
                            "mode": "batch",
                            "model": self.model,
                            "zone_id": zone_id,
                            "image_path": str(image_path),
                            "target_count": len(items),
                            "attempt": api_calls,
                            "parsed_ok": False,
                            "validation_error": last_error,
                            "raw_text": raw_text,
                        },
                    )
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": f"上一次输出未通过 JSON 校验（{last_error}），请只输出包含 results 数组的合法 JSON。",
                    }
                )

        # Conservative fail-safe for any missing target ID so no alert is silently dropped
        for tid, _, _, dec in items:
            if tid not in parsed:
                parsed[tid] = VLMVerdict(
                    is_valid_alert=True,
                    false_positive_reason="none",
                    event_type="unclear_or_occluded",
                    scene_description=f"批量 VLM 未返回目标 #{tid} 的有效 JSON（{last_error[:60]}），已按保守策略转交人工核查。",
                    risk_level="medium",
                    confidence=0.35,
                )
        return parsed, api_calls

    def verify(
        self,
        image_path: str | Path,
        detection: Detection,
        match: RecognitionMatch,
        decision: RouteDecision,
        zone_id: str,
        reference_image_path: str | Path | None = None,
    ) -> Tuple[VLMVerdict, int]:
        """Verify a routed frame. Optionally includes the enrolled gallery portrait for 1-to-1 comparison.

        Returns (VLMVerdict, attempts_used).
        """
        if self.mock_mode or self._client is None:
            return self._mock_verify(Path(image_path), match, decision, zone_id), 1

        full_b64, crop_b64 = encode_dual_images(image_path, detection)
        user_content: List[dict] = []
        ref_note = ""
        use_ref = (
            reference_image_path is not None
            and Path(reference_image_path).exists()
            and decision.bucket in {"gray_zone", "blacklist_hit"}
        )
        if use_ref:
            ref_note = (
                f"\n补充核验：第 3 张图是底库登记的「{match.identity}」正脸证件照。"
                "请直接对比两张人脸的眉眼、鼻梁、脸型与发际线等可见特征："
                "只有确认为同一人且无恶意风险/翻拍欺骗时才可放行；"
                "若明显不是同一人（即使戴口罩或光照正常），必须判为 is_valid_alert=true（unauthorized_intrusion）。"
                "请在 scene_description 中明确写出与底库照片的比对结论。"
            )

        user_context = (
            f"监控区域: {zone_id}\n"
            f"小模型初筛结果: identity={match.identity}, similarity={match.similarity:.3f}, "
            f"is_blacklist={match.is_blacklist}\n"
            f"路由原因: {decision.reason}{ref_note}\n"
            "请结合提供的图像输出 JSON 研判结果。"
        )
        user_content.append({"type": "text", "text": user_context})
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{full_b64}"}})
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop_b64}"}})
        if use_ref and reference_image_path is not None:
            ref_b64 = encode_reference_image(reference_image_path)
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"}})

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        last_error = ""
        for attempt in range(1, 3):
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=400,
            )
            raw_text = resp.choices[0].message.content or ""
            try:
                verdict = parse_vlm_verdict(raw_text)
                if self.log_dir is not None:
                    log_vlm_raw_event(
                        self.log_dir,
                        {
                            "mode": "single_3img" if use_ref else "single_2img",
                            "model": self.model,
                            "zone_id": zone_id,
                            "image_path": str(image_path),
                            "identity": match.identity,
                            "similarity": round(match.similarity, 4),
                            "bucket": decision.bucket,
                            "attempt": attempt,
                            "parsed_ok": True,
                            "validation_error": "",
                            "raw_text": raw_text,
                        },
                    )
                return verdict, attempt
            except Exception as exc:
                last_error = str(exc)
                if self.log_dir is not None:
                    log_vlm_raw_event(
                        self.log_dir,
                        {
                            "mode": "single_3img" if use_ref else "single_2img",
                            "model": self.model,
                            "zone_id": zone_id,
                            "image_path": str(image_path),
                            "identity": match.identity,
                            "similarity": round(match.similarity, 4),
                            "bucket": decision.bucket,
                            "attempt": attempt,
                            "parsed_ok": False,
                            "validation_error": last_error,
                            "raw_text": raw_text,
                        },
                    )
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"上一次输出未通过 JSON 校验（错误：{last_error}）。"
                            "请严格只输出一个合法 JSON 对象，不要附加任何说明。"
                        ),
                    }
                )

        # Conservative fail-safe: escalate to manual check instead of silently dropping a potential alert
        return (
            VLMVerdict(
                is_valid_alert=True,
                false_positive_reason="none",
                event_type="unclear_or_occluded",
                scene_description=f"VLM 两次返回非标准 JSON（{last_error[:80]}），已按保守策略转交人工核查。",
                risk_level="medium",
                confidence=0.35,
            ),
            2,
        )

    @staticmethod
    def _mock_verify(
        image_path: Path,
        match: RecognitionMatch,
        decision: RouteDecision,
        zone_id: str,
    ) -> VLMVerdict:
        name = image_path.stem.lower()
        if decision.bucket == "blacklist_hit" or "blacklist" in name:
            return VLMVerdict(
                is_valid_alert=True,
                false_positive_reason="none",
                event_type="blacklist_hit",
                scene_description=f"区域 {zone_id} 出现疑似黑名单人员 {match.identity}，画面为真实自然人，建议立即静默布控核查。",
                risk_level="high",
                confidence=0.91,
            )
        if "poster" in name or "screen" in name:
            return VLMVerdict(
                is_valid_alert=False,
                false_positive_reason="poster_or_screen",
                event_type="poster_or_screen",
                scene_description="检测框内目标位于宣传海报或电子屏幕边框内，属于平面翻拍误检，非真实人员闯入。",
                risk_level="low",
                confidence=0.93,
            )
        if "reflect" in name:
            return VLMVerdict(
                is_valid_alert=False,
                false_positive_reason="reflection",
                event_type="reflection",
                scene_description="检测目标为玻璃幕墙镜像反光人影，未发现真实人员进入受控区域。",
                risk_level="low",
                confidence=0.90,
            )
        if "outside" in name:
            return VLMVerdict(
                is_valid_alert=False,
                false_positive_reason="outside_zone",
                event_type="outside_zone",
                scene_description="人员位于警戒线外围公共通道正常经过，未发生越界或异常停留。",
                risk_level="low",
                confidence=0.87,
            )
        if "dark" in name or "low_light" in name or "side" in name:
            return VLMVerdict(
                is_valid_alert=False,
                false_positive_reason="low_light_backlight",
                event_type="low_light_backlight",
                scene_description="现场逆光/暗光或侧脸角度导致特征置信度下降，目标衣着姿态正常，判断为环境光照误报。",
                risk_level="low",
                confidence=0.86,
            )
        if "mask" in name or "occlusion" in name or "hard" in name:
            return VLMVerdict(
                is_valid_alert=False,
                false_positive_reason="mask_or_occlusion",
                event_type="mask_or_occlusion",
                scene_description="白名单人员佩戴口罩/非恶意遮挡导致 ArcFace 相似度偏低，无尾随或越界行为，判断为正常通行。",
                risk_level="low",
                confidence=0.89,
            )
        if "loiter" in name or "unclear" in name:
            return VLMVerdict(
                is_valid_alert=True,
                false_positive_reason="none",
                event_type="unclear_or_occluded",
                scene_description=f"{zone_id} 出现遮挡严重或无正脸目标，单帧无法确认身份，建议派巡逻人员核实。",
                risk_level="medium",
                confidence=0.84,
            )
        return VLMVerdict(
            is_valid_alert=True,
            false_positive_reason="none",
            event_type="unauthorized_intrusion",
            scene_description=f"未登记陌生人员进入受控区域 {zone_id}，排除海报/反光/口罩误报，确认为有效异常告警。",
            risk_level="high",
            confidence=0.88,
        )


def verdict_to_json(verdict: VLMVerdict) -> str:
    return json.dumps(verdict.model_dump(), ensure_ascii=False, indent=2)
