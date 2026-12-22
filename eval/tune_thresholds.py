from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import load_settings
from perception import ArcFaceRecognizer, YOLODetector
from perception.recognizer import SUPPORTED_IMAGE_EXTS


def infer_bucket_label(filename: str) -> str:
    low = filename.lower()
    if low.startswith("lfw_normal_"):
        return "normal_pos"
    if any(k in low for k in ("stranger", "street", "group", "unknown", "blacklist")):
        return "stranger"
    if any(k in low for k in ("mask", "dark", "low_light", "side", "glass", "occlusion", "hard", "poster", "screen")):
        return "hard_pos"
    if any(k in low for k in ("empty", "coffee", "landscape")):
        return "no_person"
    return "normal_pos"


def collect_scores(scan_dir: Path) -> List[Tuple[str, str, str, float]]:
    """Run local YOLOv8 + ArcFace only (0 API cost!). Returns [(file, bucket, matched_name, similarity)]."""
    s = load_settings()
    det = YOLODetector(s.yolo_model_path, mock_mode=False)
    rec = ArcFaceRecognizer(s.gallery_dir, mock_mode=False)

    rows: List[Tuple[str, str, str, float]] = []
    for p in sorted(scan_dir.iterdir()):
        if p.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        bucket = infer_bucket_label(p.name)
        boxes = det.detect(p)
        if not boxes:
            rows.append((p.name, bucket, "no_person", 0.0))
            continue
        # Score the most prominent detection per photo
        boxes.sort(key=lambda b: (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]), reverse=True)
        m = rec.recognize(p, boxes[0])
        rows.append((p.name, bucket, m.identity, float(m.similarity)))
    return rows


def sweep_thresholds(rows: List[Tuple[str, str, str, float]]) -> str:
    lines = [
        "# 双阈值本地调优报告（0 API 费用）",
        "",
        "## 1. 实测 ArcFace 余弦相似度分布",
        "",
        "| 图片文件 | 类别推断 | 匹配身份 | 相似度 | 当前路由 (`0.40 / 0.75`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, bucket, identity, sim in rows:
        if identity == "no_person":
            route = "跳过（无人）"
        elif sim >= 0.75:
            route = "直接放行"
        elif sim >= 0.40:
            route = "灰区 → VLM"
        else:
            route = "陌生人 → VLM"
        lines.append(f"| `{name}` | `{bucket}` | `{identity}` | **{sim:.4f}** | {route} |")

    candidates = [(0.35, 0.65), (0.35, 0.70), (0.40, 0.70), (0.40, 0.75), (0.40, 0.80), (0.45, 0.80)]
    valid = [r for r in rows if r[2] != "no_person"]
    pos_normal = [r for r in valid if r[1] == "normal_pos"]
    pos_hard = [r for r in valid if r[1] == "hard_pos"]
    neg_stranger = [r for r in valid if r[1] == "stranger"]

    lines += [
        "",
        "## 2. 不同 `(low, pass)` 阈值对比",
        "",
        "| 灰区下界 `low` | 放行上界 `pass` | VLM 触发率 ↓ | 正常正脸直通率 ↑ | 难例送 VLM 率 | 陌生人拦截率 ↑ |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for low, high in candidates:
        n_v = max(len(valid), 1)
        triggered = sum(1 for r in valid if r[3] < high)
        norm_pass = sum(1 for r in pos_normal if r[3] >= high)
        hard_vlm = sum(1 for r in pos_hard if low <= r[3] < high)
        str_alert = sum(1 for r in neg_stranger if r[3] < low)
        lines.append(
            f"| {low:.2f} | {high:.2f} | {triggered / n_v * 100:.1f}% ({triggered}/{len(valid)}) | "
            f"{norm_pass / max(len(pos_normal), 1) * 100:.1f}% | "
            f"{hard_vlm / max(len(pos_hard), 1) * 100:.1f}% | "
            f"{str_alert / max(len(neg_stranger), 1) * 100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune dual thresholds locally with 0 API cost.")
    parser.add_argument("--dir", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "images")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "eval" / "output" / "threshold_report.md")
    args = parser.parse_args()

    rows = collect_scores(args.dir)
    md = sweep_thresholds(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved threshold report to: {args.output}")


if __name__ == "__main__":
    main()
