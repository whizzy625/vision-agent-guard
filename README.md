# vision-agent-guard

面向复杂非约束安防场景（商场、展馆、园区）的**多模态视觉感知与 Agent 异常处置系统**。

在传统 **YOLOv8 + Soft-NMS + ArcFace + FAISS** 人脸识别初筛链路基础上，升级为 **「本地毫秒级初筛路由 → 一图多框合并 VLM 语义复核 → 混合 RAG 应急预案检索 → Function Calling 并发工单闭环」**，重点解决三个核心痛点：

- **降误报**：过滤口罩/非恶意遮挡、暗光逆光、海报/屏幕翻拍、玻璃反光及警戒线外路人。
- **省算力**：通过双阈值路由拦截高置信度白名单帧（不调用 VLM）；多人场景采用 `#1~#N` 编号单图合并复核（6 人合照 VLM 调用从 6 次降至 1 次）。
- **业务闭环**：确认真异常后自动检索 SOP 预案、查询近 30 分钟同区域告警历史防风暴，并创建/合并标准化 `P0/P1/P2` 工单。

> 支持在无独立显卡的 Apple Silicon / CPU 笔记本上运行：视觉检测、特征提取、SQLite 工具与本地混合 RAG 在本地运行；VLM / LLM 通过 OpenAI 兼容接口（默认适配阿里云百炼 `qwen3-vl-plus` + `qwen3.6-flash`）调用。同时内置 `MOCK_MODE`，**零 API Key 即可跑通单测、评测、API 与演示页面**。

## 系统架构

![vision-agent-guard architecture](docs/architecture.png)

## 核心特性

1. **高实时本地感知与双阈值路由（`perception/`）**
   - `YOLOv8n + Gaussian Soft-NMS`（默认先框人体保留环境上下文，减少密集场景漏检与背身漏人）。
   - `InsightFace (buffalo_l / ArcFace)` 512 维 L2 归一化特征 + `FAISS IndexFlatIP` 余弦检索（未安装 `faiss` 时自动回退 NumPy 点积；含贴脸自拍 15% 外扩与全图回退检测）。
   - **按区域风险分级动态双阈值与门禁策略**：开放/门外区（`exhibition_hall`、`north_gate`）阈值宽松且工作时段陌生人仅拒止记日志（非工作时段升级 `P2`）；门内受控区（`warehouse_dock`、`server_corridor`）阈值更严，陌生人触发 `P1` 应急工单：
     - `exhibition_hall`（开放主展厅）：`0.35 / 0.65`
     - `north_gate`（门外北门）：`0.40 / 0.70`
     - `warehouse_dock`（仓库内部受控区）：`0.40 / 0.72`
     - `server_corridor`（机房内部受控区）：`0.45 / 0.80`
   - 区分 `whitelist_high`（直接放行）、`gray_zone`、`stranger_low`、`blacklist_hit`、`no_face` 与 `off_hours_unverified`。
2. **多模态语义复核与四层防幻觉（`vlm_verifier/`）**
   - 单目标传 **红框全图 + 局部裁剪双图**；命中 `gray_zone` / `blacklist_hit` 时自动追加第 3 张 **底库登记证件照**，由 `qwen3-vl-plus` 执行 **1 对 1 眉眼/发际线/脸型比对核验**（避免相似陌生人混过灰区）。
   - 多目标自动合并为 **`#1~#N` 编号单图单次调用**，显著降低延迟与 API 成本。
   - 枚举约束 + Markdown 代码块正则清洗 + Pydantic v2 强校验 + 报错回传重试 1 次 + **Fail-Safe 保守兜底**（连续解析失败强制转人工，不静默漏报）。
3. **混合 RAG 预案检索与并发 Agent 处置（`agent_dispatcher/`）**
   - 内置 `SOP-01 ~ SOP-04` 互斥安防预案（[security_sop.md](data/sop_docs/security_sop.md)），采用 **BM25 + 向量 RRF 排名融合检索**（默认纯本地 `BM25 + TF-IDF` 零成本，可选切换远程 Embedding + FAISS）。
   - 原生 OpenAI Function Calling 编排 `search_sop`、`query_recent_alerts`（30 分钟防风暴）、`dispatch_work_order`（唯一映射：`P0→SOP-04`、`P1→SOP-03`、`P2→SOP-02`；同区域同事件自动合并，累计 ≥3 次标记 `alert_storm`，≥5 次自动升级 `P2→P1→P0`）。
   - `ThreadPoolExecutor` 并发派单 + `threading.RLock` 线程安全 SQLite 存储。
4. **交付与演示界面**
   - **Gradio 3 页可视化演示台**（`app_gradio.py`）：单图/摄像头检测与处置、一键实时录入人脸名单（无需重启）、工单与统计看板。
   - **FastAPI REST 服务**（`api.py`）：`/health`、`/api/v1/analyze`、`/api/v1/work-orders`、`/api/v1/alerts`。
   - **Dockerfile & docker-compose.yml** 一键部署。
   - **0 API 费用双阈值调优脚本**（`eval/tune_thresholds.py`）与端到端对比评测（`eval/eval_pipeline.py`）。

## 目录结构

```text
vision-agent-guard/
├── config.py                    # 统一环境变量配置（含 macOS OpenMP 兼容设置）
├── pipeline.py                  # 端到端流水线（批量 VLM + 并发 Agent + 分阶段耗时）
├── api.py                       # FastAPI 接口服务
├── app_gradio.py                # Gradio 3 页演示台（检测 / 一键录人 / 工单看板）
├── perception/
│   ├── detector.py              # YOLOv8 + Gaussian Soft-NMS
│   ├── recognizer.py            # ArcFace + FAISS 检索 + 实时人脸录入
│   └── router.py                # 双阈值大小模型路由
├── vlm_verifier/
│   ├── schemas.py               # Pydantic 防幻觉 Schema + JSON 围栏清洗
│   └── verifier.py              # 双图/多框编号 VLM 复核（含重试与 Fail-Safe 兜底）
├── agent_dispatcher/
│   ├── rag_sop.py               # SOP Markdown 切分 + BM25/向量 RRF 混合检索
│   ├── tools.py                 # 线程安全 SQLite 工具集（防告警风暴与工单升级）
│   └── agent.py                 # 原生 Function Calling 编排与异常重试
├── data/
│   ├── sop_docs/security_sop.md # 安防应急预案（SOP-01 ~ SOP-04 互斥精简版）
│   ├── gallery/                 # 人脸底库目录（本地照片已在 .gitignore 屏蔽）
│   ├── hard_cases/              # 难例测试集说明与 labels.example.json
│   └── self_test/               # 个人双阈值自测说明
├── eval/
│   ├── eval_pipeline.py         # 纯 CV vs 升级版对比评测
│   └── tune_thresholds.py       # 0 API 费用双阈值本地扫描脚本
├── docs/architecture.png        # 系统架构图
├── tests/test_core.py           # 核心单元测试与端到端冒烟测试（14 项）
├── Dockerfile & docker-compose.yml
└── requirements.txt / requirements-cv.txt
```

## 快速开始

### 1. 安装依赖

```bash
conda create -n vlm-guard python=3.12 -y
conda activate vlm-guard

pip install -r requirements.txt
# 需要本地运行真实 YOLOv8 + ArcFace 推理时再安装：
pip install -r requirements-cv.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 在 .env 中填入阿里云百炼 DASHSCOPE_API_KEY（未填时自动进入 MOCK_MODE）
```

> 默认 `USE_REMOTE_EMBEDDINGS=false`，SOP 检索走纯本地 `BM25 + TF-IDF`（0 费用）。如需使用任意 OpenAI 兼容接口（例如本地 Ollama `http://127.0.0.1:11434/v1`），直接修改 `.env` 中的 `OPENAI_BASE_URL`、`VLM_MODEL` 与 `LLM_MODEL` 即可。

### 3. 运行测试与冒烟评测

```bash
# 单元测试（14/14）
pytest -v

# 离线冒烟评测（无需 API Key 与真实照片）
python eval/eval_pipeline.py --demo-mock

# 0 API 费用本地双阈值扫描
python eval/tune_thresholds.py --dir data/self_test
```

### 4. 启动演示 / API / Docker

```bash
# Gradio 3 页可视化演示台（http://127.0.0.1:7860）
python app_gradio.py

# FastAPI 接口文档（http://127.0.0.1:8000/docs）
uvicorn api:app --reload --port 8000

# Docker 一键启动
docker compose up --build
```

## 原型验证记录（LFW 跨照片 + 复杂场景实测）

> 说明：以下数据来自本机 20 样本原型验证集（10 组 LFW 同一人不同照片、3 名未录入 LFW 陌生人、7 张口罩/暗光/海报/人群/空场景图），用于验证全链路工程效果与优化权衡，不代表大规模商用监控指标。

### 1. 20 样本对比评测（阈值 `0.40 / 0.70`，`qwen3-vl-plus` + `qwen3.6-flash`）

| 指标 | 纯 CV（`YOLOv8n + ArcFace`） | `vision-agent-guard`（升级版） |
| :--- | :---: | :---: |
| 误报率 FPR ↓ | 53.33%（FP=8） | **0.0%**（FP=0，8 个误报全拦截） |
| 精确率 Precision ↑ | 38.46% | **100.0%** |
| 召回率 Recall ↑ | 100.0% | **80.0%**（TP=4, FN=1） |
| 平均耗时 (ms/帧) | 148.03 | 9,322.25（含 VLM 复核与工具派单） |
| VLM 触发率（省算力） | — | **65.0%**（13/20，跳过 35% 帧） |

- **典型拦截案例**：`masked_eileen.png`（相似度 `0.6715` 落入灰区）与 7 张 LFW 跨照员工均被准确识别放行；引入 **3 图 1v1 底库比对** 后，VLM 能明确比对发际线、眉骨、鼻梁与下颌轮廓确认为同一人。
- **诚实 Bad Case（FN=1）**：`stranger_zidane.jpg` 因背景虚化与高对比度成像特征，被 `qwen3-vl-plus` 误判为“体育大屏/海报翻拍”（`poster_or_screen`），体现了小样本阶段降误报与召回率之间的真实权衡。

### 2. 多人合照合并复核实测（6 人全陌生人合照）

- 由串行逐人调用（6 次 VLM API、约 45~60s）重构为 `#1~#6` 编号单图合并复核 + 并发派单，VLM 调用次数降至 **1 次**（输入图像费用降至 **1/6**），端到端耗时约 **`19.2s`**（本地 CV 约 `0.70s`）。

### 3. 已知局限与下一步演进

- 高分白名单海报（如 `poster_eileen.png` 相似度 `0.9834`）仍可能绕过双阈值（缺少活体检测），需补充红外/深度活体与多边形 ROI 电子围栏。
- 当前分区域阈值仅在小样本上验证了风险分级方向；商用落地需在更大规模真实监控集上画 FAR/FRR 曲线校准，并升级为多路 RTSP + ByteTrack 追踪、内网量化小 VLM 私有化部署及 PostgreSQL + Redis 架构。

## License

MIT
