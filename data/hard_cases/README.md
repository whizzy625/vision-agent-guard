# 难例测试集目录（hard_cases）

请把 **30~50 张带背景的完整场景图**（不要裁成证件照大头贴）放到 `images/` 目录，并参考 `labels.example.json` 复制出 `labels.json`。

## 建议样本配比（共 45 张）
1. **normal（10 张）**：正常光照下的白名单正脸通行图 → 验证高置信度直接放行、省去 VLM 调用。
2. **hard_pos（15 张）**：白名单人员佩戴口罩、墨镜、低头、逆光/暗光、侧脸、手部遮挡 → 验证传统 CV 误报被 VLM 纠正。
3. **false_positive_distractor（10 张）**：海报人物、手机/显示器屏幕翻拍、玻璃反光、警戒线外路人 → 验证 VLM 抗欺骗与场景语义判断。
4. **real_anomaly（10 张）**：未登记陌生人闯入受控区域 / 徘徊 / 黑名单人员 → 验证召回率与 RAG + Agent 工单派发闭环。

## 标注格式（`labels.json`）
见同目录 `labels.example.json`：
- `is_anomaly`: `true` 表示真实异常（应该告警并派工单）；`false` 表示正常或误报干扰（应该放行或抑制）。
- `category`: `normal` | `hard_pos` | `poster_or_screen` | `reflection` | `outside_zone` | `stranger` | `blacklist`。
- `zone_id`: 对应 `security_sop.md` 中的区域编号，如 `exhibition_hall`、`north_gate`、`server_corridor`、`warehouse_dock`。
