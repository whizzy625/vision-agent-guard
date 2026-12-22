from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import load_settings
from pipeline import FrameAnalysisResult, VisionAgentGuardPipeline


def _make_demo_dataset(base_dir: Path) -> Path:
    """Create tiny synthetic placeholder images solely for offline pipeline smoke testing."""
    img_dir = base_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("normal_01.jpg", "normal", "exhibition_hall", False, "Normal whitelist pass"),
        ("normal_02.jpg", "normal", "north_gate", False, "Normal whitelist pass"),
        ("hard_mask_01.jpg", "hard_pos", "exhibition_hall", False, "Masked employee gray zone"),
        ("hard_dark_01.jpg", "hard_pos", "north_gate", False, "Backlight/low-light employee"),
        ("hard_side_01.jpg", "hard_pos", "exhibition_hall", False, "Side profile employee"),
        ("poster_01.jpg", "poster_or_screen", "exhibition_hall", False, "Poster portrait false positive"),
        ("reflect_01.jpg", "reflection", "exhibition_hall", False, "Glass reflection false positive"),
        ("outside_01.jpg", "outside_zone", "warehouse_dock", False, "Passerby outside fence"),
        ("stranger_01.jpg", "stranger", "server_corridor", True, "Unauthorized intrusion"),
        ("loiter_01.jpg", "loitering", "north_gate", True, "Suspicious loitering"),
        ("blacklist_01.jpg", "blacklist", "exhibition_hall", True, "Blacklist person hit"),
    ]
    labels = []
    for fname, cat, zone, is_anom, note in specs:
        p = img_dir / fname
        if not p.exists():
            img = Image.new("RGB", (640, 480), color=(36, 48, 68))
            draw = ImageDraw.Draw(img)
            draw.rectangle([160, 72, 480, 408], outline=(200, 220, 240), width=4)
            draw.text((180, 220), f"SYNTHETIC DEMO\n{fname}\n({cat})", fill=(240, 245, 255))
            img.save(p, format="JPEG")
        labels.append(
            {
                "image": f"images/{fname}",
                "category": cat,
                "zone_id": zone,
                "is_anomaly": is_anom,
                "note": note,
            }
        )
    labels_path = base_dir / "labels.json"
    labels_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    return labels_path


def _confusion(records: List[Tuple[bool, bool]]) -> Dict[str, int]:
    tp = sum(1 for y, p in records if y and p)
    fp = sum(1 for y, p in records if not y and p)
    tn = sum(1 for y, p in records if not y and not p)
    fn = sum(1 for y, p in records if y and not p)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _metrics(cm: Dict[str, int]) -> Dict[str, float]:
    fpr = cm["fp"] / max(cm["fp"] + cm["tn"], 1)
    recall = cm["tp"] / max(cm["tp"] + cm["fn"], 1)
    precision = cm["tp"] / max(cm["tp"] + cm["fp"], 1)
    return {"fpr": round(fpr * 100, 2), "recall": round(recall * 100, 2), "precision": round(precision * 100, 2)}


def run_evaluation(labels_path: Path, output_dir: Path, force_mock: bool = False) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    items = json.loads(labels_path.read_text(encoding="utf-8"))
    base_dir = labels_path.parent

    settings = load_settings()
    eval_db = output_dir / "eval_guard.db"
    if eval_db.exists():
        eval_db.unlink()
    eval_settings = settings.__class__(**{**settings.__dict__, "db_path": eval_db, "mock_mode": force_mock or settings.mock_mode})
    pipeline = VisionAgentGuardPipeline(settings=eval_settings, force_mock=force_mock)

    cv_pairs: List[Tuple[bool, bool]] = []
    full_pairs: List[Tuple[bool, bool]] = []
    details: List[Dict] = []
    saved_cases: List[Dict] = []
    vlm_triggered = 0
    cv_latencies: List[float] = []
    total_latencies: List[float] = []

    for item in items:
        img_path = base_dir / item["image"]
        truth = bool(item["is_anomaly"])
        res: FrameAnalysisResult = pipeline.analyze_image(img_path, zone_id=item.get("zone_id", "exhibition_hall"))

        cv_pred = res.pure_cv_alert_raised
        full_pred = res.final_alert_raised
        cv_pairs.append((truth, cv_pred))
        full_pairs.append((truth, full_pred))
        if res.triggered_vlm:
            vlm_triggered += 1
        cv_latencies.append(res.cv_latency_ms)
        total_latencies.append(res.total_latency_ms)

        record = {
            "image": item["image"],
            "category": item.get("category", "unknown"),
            "zone_id": item.get("zone_id", "exhibition_hall"),
            "ground_truth_anomaly": truth,
            "pure_cv_alert": cv_pred,
            "pipeline_alert": full_pred,
            "triggered_vlm": res.triggered_vlm,
            "cv_latency_ms": round(res.cv_latency_ms, 2),
            "total_latency_ms": round(res.total_latency_ms, 2),
            "result": res.to_dict(),
        }
        details.append(record)

        if cv_pred and not truth and not full_pred:
            saved_cases.append(
                {
                    "image": item["image"],
                    "category": item.get("category", "unknown"),
                    "reason": res.targets[0].vlm_verdict.false_positive_reason if res.targets and res.targets[0].vlm_verdict else "unknown",
                    "description": res.targets[0].vlm_verdict.scene_description if res.targets and res.targets[0].vlm_verdict else "",
                }
            )

    n = max(len(items), 1)
    cv_cm = _confusion(cv_pairs)
    full_cm = _confusion(full_pairs)
    cv_m = _metrics(cv_cm)
    full_m = _metrics(full_cm)
    vlm_rate = round((vlm_triggered / n) * 100, 2)
    avg_cv_ms = round(sum(cv_latencies) / n, 2)
    avg_total_ms = round(sum(total_latencies) / n, 2)

    summary = {
        "mode": pipeline.mock_mode and "mock_synthetic" or "real",
        "num_samples": len(items),
        "vlm_trigger_rate_pct": vlm_rate,
        "pure_cv": {"confusion": cv_cm, "metrics_pct": cv_m, "avg_latency_ms": avg_cv_ms},
        "vision_agent_guard": {"confusion": full_cm, "metrics_pct": full_m, "avg_latency_ms": avg_total_ms},
        "rescued_false_positives": saved_cases,
        "details": details,
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    mode_banner = (
        "> **注意：本次运行为 `MOCK` 离线流程冒烟测试（占位图 + 规则模拟 VLM），仅用于验证代码链路与指标计算逻辑，请勿将此数据写入简历。** "
        "填入真实 `data/gallery/`、`data/hard_cases/` 与阿里云百炼 API Key 后运行 `python eval/eval_pipeline.py` 获取真实评测指标。"
        if pipeline.mock_mode
        else "> 本次运行为 **真实模型 + 真实测试集** 评测结果。"
    )

    report_lines = [
        "# vision-agent-guard 评测报告",
        "",
        mode_banner,
        "",
        f"- 样本总数：{len(items)}",
        f"- VLM 触发率（省算力指标）：**{vlm_rate}%**（{vlm_triggered}/{len(items)}）",
        "",
        "## 指标对比：纯 CV vs. 大小模型协同 + Agent",
        "",
        "| 指标 | 纯 CV（YOLOv8 + ArcFace） | vision-agent-guard（双阈值 + VLM） |",
        "| :--- | :---: | :---: |",
        f"| 误报率 FPR ↓ | {cv_m['fpr']}% | {full_m['fpr']}% |",
        f"| 召回率 Recall ↑ | {cv_m['recall']}% | {full_m['recall']}% |",
        f"| 精确率 Precision ↑ | {cv_m['precision']}% | {full_m['precision']}% |",
        f"| 平均耗时 (ms/帧) | {avg_cv_ms} | {avg_total_ms} |",
        "",
        "## 被 VLM 成功拦截的误报案例",
        "",
    ]
    if saved_cases:
        for case in saved_cases[:5]:
            report_lines.append(f"- `{case['image']}`（{case['category']} → `{case['reason']}`）：{case['description']}")
    else:
        report_lines.append("- （暂无被拦截的误报案例）")

    (output_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Pure CV vs. vision-agent-guard pipeline.")
    parser.add_argument("--labels", type=Path, default=PROJECT_ROOT / "data" / "hard_cases" / "labels.json")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "eval" / "output")
    parser.add_argument("--mock", action="store_true", help="Force offline mock mode.")
    parser.add_argument("--demo-mock", action="store_true", help="Generate synthetic placeholder images and run mock smoke test.")
    args = parser.parse_args()

    if args.demo_mock:
        labels_path = _make_demo_dataset(args.output / "demo_dataset")
        summary = run_evaluation(labels_path, args.output, force_mock=True)
    else:
        if not args.labels.exists():
            raise FileNotFoundError(
                f"Labels file not found: {args.labels}. "
                "See data/hard_cases/README.md or run with --demo-mock for an offline smoke test."
            )
        summary = run_evaluation(args.labels, args.output, force_mock=args.mock)

    print(f"Mode: {summary['mode']} | Samples: {summary['num_samples']} | VLM trigger rate: {summary['vlm_trigger_rate_pct']}%")
    print(f"Pure CV  -> {summary['pure_cv']['metrics_pct']} | avg {summary['pure_cv']['avg_latency_ms']} ms")
    print(f"Upgraded -> {summary['vision_agent_guard']['metrics_pct']} | avg {summary['vision_agent_guard']['avg_latency_ms']} ms")
    print(f"Report written to: {args.output / 'report.md'}")


if __name__ == "__main__":
    main()
