# Fly_snow
# 反诈助手系统 — Anti-Fraud Assistant
---

基于多智能体协作的实时反诈拦截系统，融合 OCR 截图识别、ASR 语音转写、视觉关键词规则检测、规则引擎、RAG 检索增强与大语言模型审核，对用户对话进行多维度风险感知与决策，实现毫秒级诈骗预警与拦截。

---

## 系统架构

```
用户终端（APP/Web）
       │
       ▼
┌─────────────────────────────────────────────┐
│              FastAPI 网关 (server.py)         │
├─────────────────────────────────────────────┤
│                                               │
│  ┌──────────┐  ┌──────────┐  ┌────────────┐  │
│  │ 感知层    │  │ 规则层    │  │ 审核层      │  │
│  │ OCR/ASR  │  │ Rule     │  │ DeepSeek   │  │
│  │ 视觉检测  │  │ Engine   │  │ LLM Review │  │
│  └────┬─────┘  └────┬─────┘  └─────┬──────┘  │
│       │             │              │          │
│       └──────┬──────┴──────┬───────┘          │
│              │             │                  │
│       ┌──────▼────┐  ┌─────▼──────┐          │
│       │ RAG 检索   │  │ 决策层      │          │
│       │ Qdrant    │  │ Decision   │          │
│       └───────────┘  └─────┬──────┘          │
│                            │                  │
│               ┌────────────▼──────────┐       │
│               │  风险等级 & 动作输出    │       │
│               │  low/medium/high/critical│    │
│               └───────────────────────┘       │
└─────────────────────────────────────────────┘
```

### 处理流程

1. **感知层** — 多渠道采集：聊天文本提取、截图 OCR 识别、语音 ASR 转写、视觉关键词规则检测
2. **规则引擎** — 命中欺诈规则库，计算基础风险评分（多规则衰减机制）
3. **RAG 检索** — 向量检索历史诈骗案例与知识库，提供相似案例佐证
4. **LLM 审核** — DeepSeek 大模型语义分析：类型判定、证据提取、歧义识别
5. **决策层** — 融合规则分 + RAG + LLM + 多信号加成，输出最终风险等级与处置动作

### 风险等级

| 等级 | 阈值 | 动作 |
|------|------|------|
| `low` | < 0.4 | 温和提醒 + 日志记录 |
| `medium` | ≥ 0.4 | 强提醒 + 二次确认弹窗 |
| `high` | ≥ 0.5 | 建议中断转账 + 预警监护人 |
| `critical` | ≥ 0.88 | 紧急拦截 + 通知监护人 + 最高级告警 |

---

## 项目结构

```
anti_fraud/
├── app/                        # 核心代码
│   ├── agents/                 # 多智能体模块
│   │   ├── orchestrator_agent.py    # LangGraph 编排器
│   │   ├── perception_agent.py      # 感知智能体（OCR/ASR/视觉检测）
│   │   ├── rule_engine.py           # 规则引擎
│   │   ├── risk_structure_detector.py # 风险结构检测
│   │   ├── deepseek_review_agent.py  # DeepSeek LLM 审核
│   │   ├── qwen_review_agent.py      # 通义千问 LLM 审核
│   │   └── risk_decision_agent.py    # 风险决策
│   ├── api/                    # API 接口层
│   │   ├── server.py               # FastAPI 主服务 + WebSocket
│   │   └── mobile_api.py           # 移动端 API 路由
│   ├── services/               # 基础服务
│   │   ├── ocr_service.py          # PaddleOCR 文字识别
│   │   ├── asr_service.py          # 语音转写服务
│   │   ├── vlm_service.py          # 视觉规则检测（VLM 桩）
│   │   ├── rag_service.py          # RAG 检索服务
│   │   ├── embedding_service.py    # 向量嵌入
│   │   ├── persistence_service.py  # 数据持久化
│   │   ├── config_loader.py        # 配置加载器
│   │   └── perception_ingest_service.py # 感知接入
│   ├── schemas/                # 数据模型
│   │   ├── events.py               # 事件定义
│   │   ├── state.py                # 状态模型
│   │   └── review.py               # 审核模型
│   └── graph/                  # LangGraph 工作流
│       └── workflow.py
├── config/                     # 配置文件
│   └── agent_requirements_template.json  # 规则/阈值/权重配置
├── scripts/                    # 工具脚本
│   ├── build_knowledge_chunks.py      # 知识库构建
│   ├── build_qdrant_index.py          # 向量索引构建
│   ├── run_full_pipeline.py           # 全链路运行
│   ├── evaluate_agent.py              # Agent 评估
│   └── evaluate_rag.py                # RAG 评估
├── test/                       # 测试用例
├── data/                       # 数据文件
│   └── knowledge/                   # 知识库 JSONL
├── 指标规范定义.md               # 指标规范详细说明
└── 反诈系统接口文档.md            # API 接口文档
```

---

## 技术栈

| 层级 | 技术 |
|------|------|
| **后端框架** | Python / FastAPI |
| **智能体编排** | LangGraph |
| **OCR 识别** | PaddleOCR |
| **语音识别** | ASR（FunASR / Whisper） |
| **视觉检测** | 关键词规则匹配（`vlm_service.py`，后续计划接入真实 VLM） |
| **规则引擎** | 自研欺诈规则库 + 衰减评分 |
| **向量检索** | Qdrant + Embedding |
| **LLM 审核** | DeepSeek / 通义千问 |
| **视频监控** | 萤石开放平台人脸识别 API（调研完成，待接入） |

---

## 快速开始

### 环境要求

- Python ≥ 3.10
- Qdrant 向量数据库

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置文件

编辑 `config/agent_requirements_template.json`，配置 API Key 和服务参数：

- DeepSeek / Qwen API Key
- Qdrant 连接地址
- OCR / ASR 模型路径

### 启动服务

```bash
python -m uvicorn app.api.server:app --host 0.0.0.0 --port 8000
```

### 运行测试

```bash
pytest test/ -v
```

---

## 评估目标

| 指标 | 目标值 |
|------|--------|
| 整体准确率 | ≥ 90% |
| 误报率 | ≤ 5% |
| 端到端延迟 | ≤ 10 秒 |

---

## 团队

- **队伍**：飞行雪绒队
- **比赛**：挑战杯
- **项目周期**：2026

---

## 许可证

仅用于学术竞赛，未经授权不得商用。
