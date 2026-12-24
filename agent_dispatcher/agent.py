from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from vlm_verifier.schemas import VLMVerdict

from .tools import TOOL_SCHEMAS, GuardToolbox

AGENT_SYSTEM_PROMPT = """你是园区安防应急处置 Agent。当收到经 VLM 复核确认的有效异常事件时，请按顺序执行以下工具调用：
1. 调用 `search_sop` 检索对应的应急预案条款；
2. 调用 `query_recent_alerts` 查询同区域近 30 分钟的历史告警，判断是否出现告警风暴（≥3 次）；
3. 调用 `dispatch_work_order` 创建或合并标准化处置工单。

唯一确定映射（严禁混淆、严禁出现“正常放行”）：
- 黑名单命中（`blacklist_hit`）→ `P0` → `SOP-04`
- 未授权陌生人进入受控区（`unauthorized_intrusion` / `high`）→ `P1` → `SOP-03`
- 身份存疑或严重遮挡核查（`unclear_or_occluded` / `medium`）→ `P2` → `SOP-02`
- `SOP-01` 仅用于不开工单的误报拦截与白名单放行，有效工单严禁引用。

完成工具调用后，用简洁中文总结命中 SOP 条款、工单号、是否合并及核查动作。"""


@dataclass
class AgentDispatchResult:
    suppressed: bool
    sop_matches: List[Dict[str, Any]] = field(default_factory=list)
    recent_alert_info: Optional[Dict[str, Any]] = None
    work_order: Optional[Dict[str, Any]] = None
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "suppressed": self.suppressed,
            "sop_matches": self.sop_matches,
            "recent_alert_info": self.recent_alert_info,
            "work_order": self.work_order,
            "tool_trace": self.tool_trace,
            "summary": self.summary,
        }


class GuardDispatcherAgent:
    """Orchestrates SOP RAG retrieval, alert-storm checks, and work-order dispatch."""

    def __init__(
        self,
        toolbox: GuardToolbox,
        api_key: str = "",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str = "qwen-plus",
        mock_mode: bool = False,
    ) -> None:
        self.toolbox = toolbox
        self.model = model
        self.mock_mode = mock_mode or not bool(api_key.strip())
        self._client = None

        if not self.mock_mode:
            from openai import OpenAI  # type: ignore

            self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=45.0)

    def handle(
        self,
        zone_id: str,
        verdict: VLMVerdict,
        is_restricted_zone: bool = True,
        non_working_hours: bool = False,
    ) -> AgentDispatchResult:
        # Always persist audit alert first (valid or suppressed false positive)
        self.toolbox.record_alert(
            zone_id=zone_id,
            event_type=verdict.event_type,
            risk_level=verdict.risk_level,
            is_valid_alert=verdict.is_valid_alert,
            summary=verdict.scene_description,
        )

        if not verdict.is_valid_alert:
            sop = self.toolbox.search_sop(verdict.event_type, verdict.risk_level, verdict.scene_description)
            clause = sop["matches"][0]["clause_id"] if sop["matches"] else "SOP-01"
            return AgentDispatchResult(
                suppressed=True,
                sop_matches=sop["matches"],
                tool_trace=[{"tool": "search_sop", "output_clause": clause}],
                summary=f"VLM 判定为误报/正常通行（{verdict.false_positive_reason}），依据 SOP-01 已抑制告警并记录审计日志。",
            )

        # Business rule: open/entrance zones simply deny access & log during working hours (no P1 spam!)
        if verdict.event_type != "blacklist_hit" and not is_restricted_zone and not non_working_hours:
            return AgentDispatchResult(
                suppressed=True,
                tool_trace=[{"tool": "access_policy", "action": "deny_and_log", "zone_id": zone_id}],
                summary=(
                    f"区域 `{zone_id}` 属于开放/门外点位（工作时段）：已执行**拒止不开门并记录审计日志**，"
                    "依据 SOP-01 不触发 P1 应急出警（非工作时段或门内受控区才会派单）。"
                ),
            )

        # Open/entrance zones after hours downgrade stranger intrusion to P2 verification (not P1 emergency)
        if verdict.event_type != "blacklist_hit" and not is_restricted_zone and non_working_hours:
            verdict = verdict.model_copy(update={"event_type": "unclear_or_occluded", "risk_level": "medium"})

        if self.mock_mode or self._client is None:
            return self._deterministic_dispatch(zone_id, verdict)

        return self._llm_tool_calling_dispatch(zone_id, verdict)

    def _deterministic_dispatch(self, zone_id: str, verdict: VLMVerdict) -> AgentDispatchResult:
        trace: List[Dict[str, Any]] = []

        sop_res = self.toolbox.execute(
            "search_sop",
            {
                "event_type": verdict.event_type,
                "risk_level": verdict.risk_level,
                "query": verdict.scene_description,
            },
        )
        trace.append({"tool": "search_sop", "args": {"event_type": verdict.event_type, "risk_level": verdict.risk_level}})

        recent_res = self.toolbox.execute("query_recent_alerts", {"zone_id": zone_id})
        trace.append({"tool": "query_recent_alerts", "args": {"zone_id": zone_id}})

        level = self._map_level(verdict.event_type, verdict.risk_level)
        top_clause = {"P0": "SOP-04", "P1": "SOP-03", "P2": "SOP-02"}.get(level, "SOP-02")
        actions = self._default_actions(level, top_clause, recent_res["alert_storm_detected"])

        wo_res = self.toolbox.execute(
            "dispatch_work_order",
            {
                "level": level,
                "zone_id": zone_id,
                "event_type": verdict.event_type,
                "summary": verdict.scene_description,
                "sop_clause": top_clause,
                "actions": actions,
            },
        )
        trace.append({"tool": "dispatch_work_order", "args": {"level": level, "sop_clause": top_clause}})

        merge_note = "（触发告警聚合）" if wo_res.get("merged") else ""
        return AgentDispatchResult(
            suppressed=False,
            sop_matches=sop_res["matches"],
            recent_alert_info=recent_res,
            work_order=wo_res,
            tool_trace=trace,
            summary=(
                f"确认有效告警，命中 {wo_res['sop_clause']}，已派发 {wo_res['level']} 工单 "
                f"{wo_res['ticket_id']}{merge_note}，当前窗口累计告警 {wo_res['alert_count']} 次。"
            ),
        )

    def _llm_tool_calling_dispatch(self, zone_id: str, verdict: VLMVerdict) -> AgentDispatchResult:
        assert self._client is not None
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"区域: {zone_id}\n"
                    f"VLM 复核结果: {json.dumps(verdict.model_dump(), ensure_ascii=False)}\n"
                    "请按流程完成 pre-check 并派发处置工单。"
                ),
            },
        ]

        sop_matches: List[Dict[str, Any]] = []
        recent_info: Optional[Dict[str, Any]] = None
        work_order: Optional[Dict[str, Any]] = None
        trace: List[Dict[str, Any]] = []
        final_summary = ""

        for _ in range(5):
            kwargs: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "tools": TOOL_SCHEMAS,
                "tool_choice": "auto",
                "temperature": 0.1,
            }
            # Disable deep thinking on Qwen3.x Flash for fast tool-calling latency (28s -> ~2-3s)
            if "qwen3" in self.model.lower():
                kwargs["extra_body"] = {"enable_thinking": False}
            try:
                resp = self._client.chat.completions.create(**kwargs)
            except Exception:
                kwargs.pop("extra_body", None)
                resp = self._client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                final_summary = msg.content or ""
                break

            messages.append(msg.model_dump(exclude_none=True))
            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    result = self.toolbox.execute(name, args)
                    trace.append({"tool": name, "args": args, "status": "ok"})
                    if name == "search_sop":
                        sop_matches = result.get("matches", [])
                    elif name == "query_recent_alerts":
                        recent_info = result
                    elif name == "dispatch_work_order":
                        work_order = result
                except Exception as exc:
                    result = {"error": str(exc), "hint": "Please check required parameters and types, then retry."}
                    trace.append({"tool": name, "status": "error", "error": str(exc)})

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        # Ensure a confirmed anomaly never slips through without a ticket
        if work_order is None:
            return self._deterministic_dispatch(zone_id, verdict)

        return AgentDispatchResult(
            suppressed=False,
            sop_matches=sop_matches,
            recent_alert_info=recent_info,
            work_order=work_order,
            tool_trace=trace,
            summary=final_summary or f"已派发工单 {work_order['ticket_id']}（{work_order['level']}）。",
        )

    @staticmethod
    def _map_level(event_type: str, risk_level: str) -> str:
        if event_type == "blacklist_hit":
            return "P0"
        if risk_level == "high" or event_type == "unauthorized_intrusion":
            return "P1"
        return "P2"

    @staticmethod
    def _default_actions(level: str, sop_clause: str, storm: bool) -> List[str]:
        actions = [f"依据 {sop_clause} 推送告警详情及前后关键帧至监控值班台"]
        if level == "P0":
            actions.append("启动静默布控并通知安防主管统筹 2 名以上机动人员稳控核查")
        elif level == "P1":
            actions.append("要求最近点位保安 3 分钟内到场核实并检查门禁状态")
        else:
            actions.append("安排值班人员或巡逻保安人工核实身份，请当事人露出全脸或刷卡确认")
        if storm:
            actions.append("近 30 分钟同区域告警频发，已触发自动合并防风暴并提示主管复盘")
        return actions
