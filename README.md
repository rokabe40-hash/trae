# KnowledgeSynth

基于 Multi-Agent 协作与 RAG 的企业知识库智能检索与深度推理问答系统。

## 架构

6 个 Agent 协作完成从问题理解到答案交付的全链路推理：

```
用户问题 → Query Intent Router
         → Task Decomposer (DAG拆解)
         → [4x Parallel Retrieval Agents]
         → Context Fusion (RRF + Reranker)
         → Synthesis Agent
         → Verification Agent
         → Final Synthesis Agent → 结构化答案
```

## 快速开始

```bash
pip install -r requirements.txt
```

## Demo (CLI)

```bash
# Mock mode (no API key needed)
python -m src.demo_cli --question "Explain how routing and verification work"

# Real LLM mode
# Set any one of: KSYNTH_API_KEY, OPENAI_API_KEY, or DEEPSEEK_API_KEY
# If DEEPSEEK_API_KEY is set, base_url defaults to https://api.deepseek.com/v1
set DEEPSEEK_API_KEY=sk-xxx
python -m src.demo_cli --real --question "Describe the DAG decomposition flow"
```

默认会在 logs/ 目录生成 JSONL 运行日志。

## 环境变量

| 变量 | 说明 | 默认值 |
|---|---|---|
| `KSYNTH_API_KEY` | API Key | 自动回退到 `OPENAI_API_KEY` → `DEEPSEEK_API_KEY` |
| `KSYNTH_BASE_URL` | API 地址 | 自动回退到 `OPENAI_BASE_URL` → `DEEPSEEK_BASE_URL` |
| `KSYNTH_PROVIDER` | 提供商标识 | `openai`（DEEPSEEK_API_KEY 存在时自动为 `deepseek`） |
| `DEEPSEEK_API_KEY` | DeepSeek API Key | 会被自动检测并使用 |
| `DEEPSEEK_BASE_URL` | DeepSeek API 地址 | `https://api.deepseek.com/v1` |
| `KSYNTH_MODEL_ROUTER` | Router 模型 | `gpt-4o-mini` |
| `KSYNTH_MODEL_DECOMPOSER` | Decomposer 模型 | `gpt-4o` |
| `KSYNTH_MODEL_SYNTHESIS` | Synthesis 模型 | `gpt-4o` |
| `KSYNTH_MODEL_VERIFICATION` | Verification 模型 | `claude-sonnet-4-6` |
| `KSYNTH_MODEL_FINAL_SYNTHESIS` | Final Synthesis 模型 | `gpt-4o` |

## 日志汇总

```bash
python -m src.core.log_summarizer logs/run_20260522_194747.jsonl
```

输出各 Agent 的 token 消耗、调用次数、耗时和预估费用。

## 项目结构

```
src/
  agents/
    router.py              # 意图路由
    task_decomposer.py     # DAG问题拆解
    synthesis_agent.py     # 上下文答案合成
    verification_agent.py  # 事实核查与溯源
    final_synthesis_agent.py # 最终结构化答案合成
  demo_cli.py              # CLI demo 入口
  retrieval/
    multi_source_fusion.py # 多源并行检索与融合
  core/
    agent_graph.py         # LangGraph 状态图编排
    logging_llm.py          # LLM 调用统计
    run_logger.py           # 运行日志输出
```
