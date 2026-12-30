from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import List, Tuple

import gradio as gr
from PIL import Image, ImageDraw

from pipeline import VisionAgentGuardPipeline
from run_logger import log_frame_run, new_run_id

_pipeline = VisionAgentGuardPipeline()


def _annotate(image_path: Path, result_dict: dict) -> Image.Image:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
    draw = ImageDraw.Draw(rgb)
    for idx, t in enumerate(result_dict.get("targets", []), start=1):
        bbox = t["detection"]["bbox"]
        route = t["route"]["bucket"]
        vlm = t.get("vlm_verdict")
        if vlm and vlm["is_valid_alert"]:
            color = (239, 68, 68)  # red: confirmed anomaly
            tag = f"#{idx} ALERT: {vlm['event_type']} ({vlm['risk_level']})"
        elif vlm and not vlm["is_valid_alert"]:
            color = (245, 158, 11)  # amber: false positive suppressed
            tag = f"#{idx} SUPPRESSED: {vlm['false_positive_reason']}"
        else:
            color = (34, 197, 94)  # green: direct pass
            tag = f"#{idx} PASS: {route}"
        draw.rectangle(bbox, outline=color, width=4)
        draw.text((bbox[0] + 6, max(4, bbox[1] - 18)), tag, fill=color)
    return rgb


def run_demo(image: Image.Image, zone_id: str, non_working_hours: bool) -> Tuple[Image.Image | None, str, str]:
    if image is None:
        return None, "请先上传或拍摄一张场景图片。", "{}"

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.convert("RGB").save(tmp.name, format="JPEG", quality=92)
        tmp_path = Path(tmp.name)

    try:
        rid = new_run_id()
        res = _pipeline.analyze_image(tmp_path, zone_id=zone_id, non_working_hours=non_working_hours, save_log=False)
        data = res.to_dict()
        annotated = _annotate(tmp_path, data)
        snap_path: str | None = None
        if _pipeline.settings.enable_run_logs:
            snap_dir = _pipeline.settings.logs_dir / "snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap_file = snap_dir / f"{rid}.jpg"
            annotated.save(snap_file, format="JPEG", quality=88)
            snap_path = str(snap_file)
            log_frame_run(data, log_dir=_pipeline.settings.logs_dir, run_id=rid, snapshot_path=snap_path)

        mode_label = "真实模型 (YOLOv8 + ArcFace + Qwen3-VL)" if data["mode"] == "real" else "模拟演示模式"
        thr = data.get("active_thresholds", {})
        thr_text = f"`low={thr.get('low', 0.40):.2f} / pass={thr.get('pass', 0.70):.2f}`" if thr else ""
        log_note = f"\n- 归因日志已保存：`logs/runs.jsonl`（ID: `{rid}`，含标注快照）" if snap_path else ""
        lines = [
            f"### 运行模式：`{mode_label}` | 区域：`{zone_id}` | 本区阈值：{thr_text}",
            (
                f"- 检出人数：**{len(data['targets'])}** | VLM 调用次数：**{data['vlm_calls_made']}** 次（多人合照已自动合并为一图多框单次调用）"
            ),
            (
                f"- 耗时明细：小模型 `{data['cv_latency_ms']} ms` | 大模型看图 `{data['vlm_latency_ms']} ms` | "
                f"Agent 并发派单 `{data['agent_latency_ms']} ms` | **总耗时 `{data['total_latency_ms']} ms`**"
            ),
            f"- 最终是否产生有效告警：**{'是（已派工单）' if data['final_alert_raised'] else '否（已放行/无异常）'}**{log_note}",
        ]
        if not data["targets"]:
            lines.append("\n> **结果：画面里没有检测到人**（不用报警，也不花 API 钱）。")
        for idx, t in enumerate(data["targets"], start=1):
            lines.append(f"\n#### 目标 #{idx}")
            lines.append(f"- 识别结果：`{t['recognition']['identity']}`（相似度=`{t['recognition']['similarity']}`）")
            lines.append(f"- 路由桶：`{t['route']['bucket']}` — {t['route']['reason']}")
            if t["vlm_verdict"]:
                lines.append(f"- VLM 研判：`{t['vlm_verdict']['scene_description']}`")
            if t["dispatch"]:
                lines.append(f"- Agent 处置：**{t['dispatch']['summary']}**")

        return annotated, "\n".join(lines), json.dumps(data, ensure_ascii=False, indent=2)
    finally:
        tmp_path.unlink(missing_ok=True)


def get_gallery_rows() -> List[List[str]]:
    return [[name, "黑名单" if is_bl else "白名单"] for name, is_bl in _pipeline.recognizer.list_identities()]


def enroll_person(image: Image.Image, name: str, is_blacklist: bool) -> Tuple[str, List[List[str]]]:
    if image is None:
        return "请先上传或拍摄一张清晰正脸照片。", get_gallery_rows()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.convert("RGB").save(tmp.name, format="JPEG", quality=95)
        tmp_path = Path(tmp.name)
    try:
        _, msg = _pipeline.recognizer.enroll_image(tmp_path, name=name, is_blacklist=is_blacklist)
        return msg, get_gallery_rows()
    finally:
        tmp_path.unlink(missing_ok=True)


def refresh_dashboard() -> Tuple[str, List[List[str]], List[List[str]]]:
    stats = _pipeline.toolbox.get_stats()
    summary_md = (
        f"### 实时统计概览（SQLite 持久化）\n"
        f"- 累计复核告警记录：**{stats['total_alerts']}** 条\n"
        f"- **成功拦截误报**：**{stats['suppressed_false_positives']}** 条（拦截率 **{stats['suppression_rate_pct']}%**）\n"
        f"- 确认有效异常：**{stats['valid_alerts']}** 条\n"
        f"- 已生成工单总数：**{stats['total_tickets']}** 张（待处理 OPEN：**{stats['open_tickets']}** 张）\n"
        f"- 当前已录入人脸名单：**{_pipeline.recognizer.gallery_size}** 人"
    )
    wo_rows = [
        [
            w["ticket_id"],
            w["level"],
            w["zone_id"],
            w["event_type"],
            w["sop_clause"],
            str(w["alert_count"]),
            w["status"],
            w["updated_at"][:19].replace("T", " "),
        ]
        for w in _pipeline.toolbox.list_work_orders(limit=30)
    ]
    alert_rows = [
        [
            a["created_at"][:19].replace("T", " "),
            a["zone_id"],
            a["event_type"],
            a["risk_level"],
            "有效告警" if a["is_valid_alert"] else "已拦截误报",
            a["summary"][:60],
        ]
        for a in _pipeline.toolbox.list_alerts(limit=30)
    ]
    return summary_md, wo_rows, alert_rows


with gr.Blocks(title="vision-agent-guard Demo") as demo:
    gr.Markdown(
        "# 面向复杂场景的多模态视觉感知与 Agent 异常处置系统\n"
        "体验 **YOLOv8 + Soft-NMS → ArcFace + FAISS → 双阈值路由 → 一图多框合并 VLM 复核 → RAG SOP + 并发工单闭环**"
    )

    with gr.Tab("1. 单图检测与处置"):
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="pil", label="上传场景图 / 摄像头拍照")
                zone_in = gr.Dropdown(
                    choices=[
                        ("exhibition_hall（开放主展厅 · 0.35/0.65 · 陌生人仅拒止记日志）", "exhibition_hall"),
                        ("north_gate（门外北门 · 0.40/0.70 · 陌生人拒开门 / 夜间 P2 核查）", "north_gate"),
                        ("warehouse_dock（仓库内部受控区 · 0.40/0.72 · 陌生人 P1 应急）", "warehouse_dock"),
                        ("server_corridor（机房内部受控区 · 0.45/0.80 · 陌生人 P1 应急）", "server_corridor"),
                    ],
                    value="north_gate",
                    label="监控区域 (zone_id · 自动切换阈值与处置级别)",
                )
                off_hours_in = gr.Checkbox(value=False, label="非工作时段（触发更严格核查）")
                btn = gr.Button("开始分析", variant="primary")
            with gr.Column():
                img_out = gr.Image(type="pil", label="检测与复核可视化（编号对应下方目标）")
                md_out = gr.Markdown(label="研判与处置摘要")
        json_out = gr.Code(label="完整决策链路输出 (JSON)", language="json")
        btn.click(run_demo, inputs=[img_in, zone_in, off_hours_in], outputs=[img_out, md_out, json_out])

    with gr.Tab("2. 一键录入人脸名单"):
        gr.Markdown("拍照或上传清晰正脸照片，填入名字即可**实时生效（无需重启网页）**。")
        with gr.Row():
            with gr.Column():
                enroll_img = gr.Image(type="pil", label="正脸照片（支持摄像头）")
                enroll_name = gr.Textbox(label="人员姓名（如 zhangsan）", placeholder="支持中文、英文、数字、下划线")
                enroll_bl = gr.Checkbox(value=False, label="标记为黑名单重点人员")
                enroll_btn = gr.Button("录入名单", variant="primary")
                enroll_status = gr.Markdown()
            with gr.Column():
                gallery_table = gr.Dataframe(
                    headers=["姓名", "名单类型"],
                    value=get_gallery_rows(),
                    interactive=False,
                    label="当前已生效人脸底库",
                )
                refresh_gal_btn = gr.Button("刷新名单")
        enroll_btn.click(
            enroll_person,
            inputs=[enroll_img, enroll_name, enroll_bl],
            outputs=[enroll_status, gallery_table],
        )
        refresh_gal_btn.click(get_gallery_rows, outputs=[gallery_table])

    with gr.Tab("3. 工单与统计看板"):
        dash_btn = gr.Button("刷新看板数据", variant="primary")
        dash_summary = gr.Markdown()
        wo_table = gr.Dataframe(
            headers=["工单号", "等级", "区域", "事件类型", "SOP条款", "累计次数", "状态", "更新时间"],
            interactive=False,
            label="应急工单列表（自动合并防风暴）",
        )
        alert_table = gr.Dataframe(
            headers=["时间(UTC)", "区域", "事件类型", "风险", "复核结果", "摘要"],
            interactive=False,
            label="最近告警与误报拦截审计日志",
        )
        dash_btn.click(refresh_dashboard, outputs=[dash_summary, wo_table, alert_table])
        demo.load(refresh_dashboard, outputs=[dash_summary, wo_table, alert_table])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
