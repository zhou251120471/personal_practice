# InsightScan 智扫通 Agent

基于 **LangChain + Ollama + Chroma** 构建的扫地机器人智能助手。以 **ReAct 范式** 驱动，让大模型自主决策调用「知识库问答」或「设备使用报告生成」两类工具，完成从问题理解、检索、生成到异常自愈的完整闭环。

---

## 一、项目定位

扫地机器人用户在日常使用中会遇到两类典型诉求：

| 诉求类型 | 典型问题 | 本项目对应能力 |
|---|---|---|
| **知识咨询** | 「长毛地毯能扫吗？」「滤网多久换一次？」 | RAG 检索问答（`RagQA`） |
| **个性化诊断** | 「帮我生成一份我的设备使用报告」 | 数据查询 + 报告生成（`ReportGeneration`） |

传统做法是写死路由规则（if 关键词命中 A 就走 A）。本项目改为 **由 LLM 自主决策**：模型读取工具清单后，输出结构化的 `Action(tool_name, args)`，Agent 执行并把结果作为观察（Observation）回灌，最多循环 3 轮直到得出答案。这套机制即 **ReAct（Reasoning + Acting）**。

---

## 二、核心特性

- **ReAct 多轮循环**：`Thought → Action → Observation` 循环，单轮失败自动进入下一轮纠正，最多 3 步（`MAX_REACT_STEPS`）
- **工具调用错误自愈**：工具名不存在、参数名写错、工具抛异常、返回空值，四种失败都会被打上统一 `Error:` 前缀并回灌模型，触发重新决策
- **合法兜底出口**：模型确实无法回答时，通过 `FinalAnswer` 伪工具输出，避免编造不存在的工具名
- **空响应防御**：LLM 返回空串或非法 JSON 时降级为 `FinalAnswer`，不会击穿整个流程
- **检索与生成解耦**：`rag_qa` 负责端到端问答，`retrieve_chunks` 单独暴露检索结果，供评测独立度量检索质量
- **完整评测体系**：检索侧 Precision@5 / Recall@5 / MRR，生成侧 ROUGE-1 / ROUGE-L / BERTScore / Faithfulness，性能侧 Avg_Latency / QPS
- **纯本地部署**：模型、嵌入、向量库全部本地运行，无外部 API 依赖

---

## 三、系统架构

### 3.1 整体流程

```
用户请求 (query + uuid)
        │
        ▼
┌─────────────────────────────────────┐
│           ReActAgent.execute        │
│  ┌───────────────────────────────┐  │
│  │ 第 1 轮                        │  │
│  │  Thought  → 选工具 + 填参数     │  │
│  │  Action   → exec_actions()     │  │
│  │  Observation → 结果回灌         │  │
│  └───────────────────────────────┘  │
│              │ 若结果为 Error:       │
│              ▼                      │
│  ┌───────────────────────────────┐  │
│  │ 第 2 轮（最多到第 3 轮）        │  │
│  │  带错误信息重新决策             │  │
│  └───────────────────────────────┘  │
│              │ 成功 / 达上限         │
│              ▼                      │
│          返回最终答案                │
└─────────────────────────────────────┘
        │
        ├──► RagQA 工具 ──► Chroma 向量检索 ──► LLM 生成答案
        │
        └──► ReportGeneration 工具
                  ├─ 1. ExtractInfo：从 query 提取时间参数
                  ├─ 2. FetchFromOtherSys：按 uuid + 时间查 CSV
                  └─ 3. 套用报告模板 → LLM 生成使用报告
```

### 3.2 RAG 问答链路

```
data/扫地机器人100问.pdf
        │  FileReader.read_pdf()
        ▼
   合并为一个 Document
        │  RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=100)
        ▼
    文本块 + 元数据（start_index / source）
        │  OllamaEmbeddings(bge-m3)
        ▼
   Chroma 持久化向量库（目录：Chroma/）
        │  db.as_retriever()
        ▼
   Top-K 相关片段 + 问题 → LLM → 答案
```

### 3.3 报告生成链路

```
query「帮我生成一份我的设备使用报告」
        │
        ▼ ExtractInfo.extract_info()
  LLM 抽取时间参数 → {"时间": "2025-01"}
        │
        ▼ FetchFromOtherSys.fetch_data_from_other_sys()
  按 用户ID + 时间 过滤 data/query_from_others/query_data.csv
        │
        ▼ generator()
  读取 prompts/report_prompt.txt，把数据填入 {INFORMATION}
        │
        ▼ LLM 生成
  结构化使用报告（概况 / 效率分析 / 耗材建议 / 行动项）
```

---

## 四、目录结构

```
InsightScan-Agent/
├── Agent/                        # 智能体核心
│   ├── Action.py                 # Action 数据模型（tool_name + args）
│   └── ReAct.py                  # ReAct 循环、工具执行、错误重试与兜底
├── Configs/                      # 配置文件
│   ├── config.yml                # LLM / 嵌入模型 / 服务地址 / 提示词路径
│   └── rag_config.yml            # 向量库路径（CHROMA_PATH）与数据路径（DATA_PATH）
├── Eval/
│   └── eval_data.csv             # 评测集：18 条 query + 参考文档 + 参考答案
├── Models/
│   └── Factory.py                # ChatModelFactory：Ollama 模型工厂（单例）
├── Tools/                        # 工具集
│   ├── RagQATool.py              # rag_qa（问答）+ retrieve_chunks（纯检索）
│   ├── ReportGenerationTool.py   # generator：报告生成总编排
│   ├── ExtractInfo.py            # 从自然语言 query 中抽取结构化参数
│   ├── FetchFromOtherSys.py      # 模拟第三方系统：按用户 ID 与时间查询设备数据
│   ├── VecStore.py               # 文档加载、切分、向量库构建与加载
│   └── ToolsManager.py           # 工具注册中心（StructuredTool 封装）
├── Utils/
│   ├── FileReader.py             # PDF / DOCX / CSV / MD 读取（建库时仅用到前三种）
│   └── PrintHandler.py           # 日志处理体系（VerboseHandler / PrintHandler / JsonFileHandler）
├── prompts/
│   ├── main.txt                  # ReAct 主提示词（工具清单 + JSON 输出格式约束）
│   └── report_prompt.txt         # 报告生成提示词（{INFORMATION} 占位）
├── Tests/                        # 各工具与链路的独立验证脚本
│   ├── data_tests.py
│   ├── extract_info_test.py
│   ├── fetch_data_from_others_test.py
│   ├── generator_test.py
│   ├── rag_test.py
│   └── data/                     # 测试用数据副本
├── data/                         # 知识库与业务数据源
│   ├── 扫地机器人100问.pdf        # 知识库原始文档
│   ├── 故障分析日志.txt
│   └── query_from_others/
│       └── query_data.csv        # 用户设备使用数据（模拟第三方系统）
├── Chroma/                       # Chroma 向量库持久化目录（运行后生成）
├── evals.py                      # 端到端评测脚本
├── main.py                       # Flask HTTP 服务入口
├── stopwords.txt                 # 中文停用词表（评测用）
└── requirements.txt              # 依赖清单
```

---

## 五、技术栈

| 层次 | 选型 | 版本 |
|---|---|---|
| LLM 运行时 | Ollama | — |
| 对话模型 | qwen3.5:4b（可配置） | — |
| 嵌入模型 | bge-m3:latest | — |
| 编排框架 | LangChain | 0.3.27 |
| LangChain-Ollama | langchain-ollama | 0.3.6 |
| 向量数据库 | ChromaDB | 0.4.24 |
| Web 框架 | Flask | 3.1.1 |
| 数值计算 | numpy / pandas | 1.26.4 / 2.3.1 |
| 中文分词 | jieba | 0.42.1 |
| 评测 | rouge_score / bert-score | 0.1.2 / 0.3.13 |
| 深度学习 | torch (CUDA 12.1) / transformers | 2.5.1 / 4.55.2 |

> 完整依赖见 [requirements.txt](requirements.txt)。注意 `torch==2.5.1+cu121` 为 GPU 版本，如无 NVIDIA 显卡需替换为 CPU 版本。

---

## 六、环境准备

### 6.1 前置条件

1. **Python 3.10+**
2. **Ollama** 已安装并运行

```bash
# 启动 Ollama 服务
ollama serve

# 拉取所需模型
ollama pull qwen3.5:4b
ollama pull bge-m3:latest
```

3. **Python 依赖**

```bash
pip install -r requirements.txt
```

4. **NLTK 停用词**（评测脚本依赖）

```python
python -c "import nltk; nltk.download('stopwords')"
```

### 6.2 模型配置

编辑 [Configs/config.yml](Configs/config.yml)：

```yaml
model_name: qwen3.5:4b                          # 对话模型
embedding_name: bge-m3:latest                   # 嵌入模型
server_url: http://127.0.0.1:11434              # Ollama 服务地址
reporter_prompt_path: prompts/report_prompt.txt # 报告提示词路径
```

> 如需切换模型，取消文件顶部的注释即可（已预留 `qwen3:32b`、`qwen3:8b`、`qwen2.5:7b`、`deepseek-v3.1:671b-cloud` 等选项）。

向量库与数据路径在 [Configs/rag_config.yml](Configs/rag_config.yml)：

```yaml
CHROMA_PATH: Chroma     # 向量库持久化目录
DATA_PATH: data         # 原始文档目录
```

---

## 七、快速开始

### 7.1 第一步：构建向量库

首次运行必须先建库（会读取 `data/` 下的文档并写入 `Chroma/`）：

```bash
cd InsightScan-Agent
python Tools/VecStore.py
```

看到向量库构建完成后，`Chroma/chroma.sqlite3` 会被生成。

> ⚠️ 知识库有任何变更（新增/修改文档）后，需重新执行此命令重建索引。

### 7.2 第二步：单独验证各模块（可选）

```bash
python Tests/rag_test.py                    # 验证 RAG 问答
python Tests/extract_info_test.py           # 验证参数提取
python Tests/fetch_data_from_others_test.py # 验证数据查询
python Tests/generator_test.py              # 验证报告生成
```

### 7.3 第三步：启动 HTTP 服务

```bash
python main.py
```

服务默认监听 `0.0.0.0:8002`。

### 7.4 第四步：调用接口

```bash
# 知识问答
curl -X POST http://127.0.0.1:8002/predict \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"这个扫地机器人能扫哪些地面？\", \"uuid\": 1001}"

# 报告生成
curl -X POST http://127.0.0.1:8002/predict \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"帮我生成一份我的设备使用报告\", \"uuid\": 1001}"
```

PowerShell 版本：

```powershell
$body = @{ query = "这个扫地机器人能扫哪些地面？"; uuid = 1001 } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8002/predict" -Method Post -Body $body -ContentType "application/json; charset=utf-8"
```

---

## 八、API 说明

### `POST /predict`

**请求体**

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `query` | string | 是 | 用户问题 |
| `uuid` | int | 否 | 用户 ID，默认 `1001`，用于报告生成时定位数据 |

**成功响应**（HTTP 200）

```json
{ "answer": "瓷砖、木地板、短毛地毯等，长毛地毯需确认机器越障能力。" }
```

**参数错误**（HTTP 400）

```json
{ "error": "请输入文本" }
```

**服务异常**（HTTP 500）

```json
{ "error": "<异常信息>" }
```

---

## 九、评测

### 9.1 运行评测

```bash
python evals.py
```

脚本会逐条跑完 `Eval/eval_data.csv` 中的 18 条样本，输出三类指标。

### 9.2 指标定义

**检索指标**（Top-5）

| 指标 | 含义 |
|---|---|
| `Precision@5` | Top-5 中命中参考文档的 chunk 占比 |
| `Recall@5` | 参考文档被 Top-5 覆盖的比例 |
| `MRR` | 每个参考文档首个命中位置的倒数均值，衡量排序质量 |

命中判定采用「完整包含 + 字符级 4-gram 覆盖率 ≥ 50%」双策略，避免短文本误判。

**生成指标**

| 指标 | 含义 |
|---|---|
| `ROUGE-1` | 单词级 n-gram 重叠，衡量词面相似度 |
| `ROUGE-L` | 最长公共子序列，衡量句式结构相似度 |
| `BERTScore` | 基于 BERT 嵌入的语义相似度，对同义改写不敏感 |
| `Faithfulness` | 参考答案关键实体被答案覆盖的比例（简化版忠实度） |

**性能指标**

| 指标 | 含义 |
|---|---|
| `Avg_Latency` | 单条请求平均端到端耗时（秒），仅统计 Agent 调用 |
| `QPS` | 每秒可处理查询数 |

### 9.3 评测集格式

`Eval/eval_data.csv` 三列：

| 列名 | 说明 |
|---|---|
| `query` | 用户问题 |
| `reference_docs` | 应被检索到的参考文档片段（Python list 字符串） |
| `reference_answer` | 理想答案 |

---

## 十、ReAct 实现细节

### 10.1 关键常量

| 常量 | 值 | 作用 |
|---|---|---|
| `MAX_REACT_STEPS` | `3` | 最大决策轮数，防止工具持续失败导致死循环 |
| `ERROR_PREFIX` | `"Error:"` | 工具失败的统一标识前缀 |
| `FINAL_ANSWER_TOOL` | `"FinalAnswer"` | 无需调用工具时的合法出口 |

### 10.2 错误处理矩阵

| 失败场景 | 处理方式 |
|---|---|
| 工具名不存在 | 返回 `Error:没找到待执行的工具...`，列出可用工具，进入下一轮 |
| 参数校验失败 | 返回 `Error:执行动作时参数有非法错误(...)`，附带字段要求 |
| 工具内部抛异常 | 捕获后返回 `Error:执行动作时发生错误(...)` |
| 工具返回空值 | 判定为失败并返回 `Error:...结果为空`，避免空串污染答案 |
| LLM 返回空响应 | 前置拦截，降级为 `FinalAnswer` 兜底 |
| LLM 输出非法 JSON | 捕获 `OutputParserException`，降级为 `FinalAnswer` 兜底 |

### 10.3 提示词约束

[prompts/main.txt](prompts/main.txt) 中硬性约束了三点：

1. **工具清单枚举**：只能使用 `RagQA`、`ReportGeneration`、`FinalAnswer` 三个名字
2. **输出格式强约束**：必须是 `Action(tool_name=..., args={...})` 形式的 JSON
3. **禁止改写 query**：用户输入什么就检索什么，不做主观改写

---

## 十一、已知限制与后续优化

以下为当前实现的客观限制，供后续迭代参考：

| 类别 | 现状 | 建议方向 |
|---|---|---|
| **用户身份传递** | `uuid` 未从 `execute` 透传到工具，报告生成恒用默认值 `1001` | 用闭包或 `contextvars` 把 uuid 注入工具，不作为 LLM 可见参数 |
| **文档格式支持** | `VecStore` 仅处理 `.docx` / `.pdf` / `.csv`，`.txt` 被跳过 | 增加 `.txt` / `.md` 分支，并改为递归遍历子目录 |
| **生成温度** | `temperature=0.7`，RAG 场景偏高，易引入文档外内容 | 问答场景降至 `0.1~0.3`，报告生成可单独配置 |
| **服务性能** | 每次请求重建 LLM 与 Agent 实例 | 提升为模块级单例，复用 Prompt 模板与解析器 |
| **多轮对话** | 每请求新建 `ChatMessageHistory`，无上下文记忆 | 按 `uuid` 维护会话历史，支持追问 |
| **日志体系** | `PrintHandler` 体系已实现但未接入，`ReAct` 中直接使用 `print` | 接入 `PrintHandler`，支持控制台 + JSON 文件双输出 |
| **向量库更新** | 每次建库全量重建，无增量 | 按文档 hash 做增量索引 |
| **Web 界面** | 仅提供 REST API | 可补充 Gradio / Streamlit 可视化界面 |

---

## 十二、依赖说明

`requirements.txt` 中包含部分与本项目无直接关系的依赖（如 `kubernetes`、`pulsar-client`、`gradio`、`streamlit`），系由环境整体导出所致。如需精简，核心依赖为：

```
langchain==0.3.27
langchain-community==0.3.27
langchain-ollama==0.3.6
chromadb==0.4.24
Flask==3.1.1
pandas==2.3.1
pypdf==5.9.0
jieba==0.42.1
rouge_score==0.1.2
bert-score==0.3.13
torch==2.5.1
transformers==4.55.2
nltk==3.10.4
```

---

## 十三、常见问题

**Q1：启动报 `Connection refused` 或 `11434` 端口拒绝连接？**
Ollama 服务未启动。执行 `ollama serve`，或确认 `Configs/config.yml` 中的 `server_url` 与实际端口一致。

**Q2：RAG 问答返回「没有找到相关内容」？**
向量库未构建或已损坏。执行 `python Tools/VecStore.py` 重建，确认 `Chroma/` 目录已生成。

**Q3：报告生成返回「未查询到数据」？**
`data/query_from_others/query_data.csv` 中不存在对应 `用户ID` + `时间` 组合。检查 CSV 内容，或确认提取到的时间格式与 CSV 中的 `时间` 列一致。

**Q4：评测报 `no such column: collections.topic`？**
ChromaDB 版本与已有向量库不兼容。需保证 chromadb 版本与建库时一致（本项为 `0.4.24`），版本不一致时删除 `Chroma/` 重新建库。

**Q5：评测很慢？**
`evals.py` 会在启动时加载 `bert-base-chinese` 用于计算 BERTScore（首次需联网下载约 400 MB）。模型加载一次后复用，请勿在循环内重复初始化。

---

## 十四、License

本项目为个人学习实践项目，仅供学习交流使用。
