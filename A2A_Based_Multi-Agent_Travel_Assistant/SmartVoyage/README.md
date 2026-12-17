# SmartVoyage —— 基于 A2A 协议的多智能体旅行助手

SmartVoyage 是一个"主控助手 + 多个专业 Agent"的旅行服务演示系统：主控端用大模型做**意图识别与任务分发**，通过 **A2A（Agent2Agent）协议**把子任务派发给天气、票务查询、票务预定三个 Agent，子 Agent 再通过 **MCP（Model Context Protocol）** 调用数据库/工具完成实际操作，最后把结果汇总成自然语言回复给用户。

---

## 一、整体架构

```
用户
 │
 ▼
主控端（main.py 命令行 / app.py Streamlit 网页）
 │  ① 意图识别 + 查询改写（LLM）
 │  ② 按意图路由
 ▼
AgentNetwork（A2A 协议，HTTP）
 ├── WeatherQueryAssistant   http://localhost:5005  天气查询 Agent
 ├── TicketQueryAssistant    http://localhost:5006  票务查询 Agent
 └── TicketOrderAssistant    http://localhost:5007  票务预定 Agent
          │            │                │
          ▼            ▼                ▼
     MCP Server   MCP Server       MCP Server
     8001 票务     8002 天气        8003 订票
          │            │                │
          └──────► MySQL: travel_rag ◄──┘
```

**分层职责说明**

| 层次 | 组件 | 职责 |
| --- | --- | --- |
| 交互层 | `main.py` / `app.py` | 接收用户输入，维护对话历史，展示结果与 Agent Card |
| 编排层 | `main.py` 中的 `intent_agent` + `process_user_input` | 意图识别、多意图拆分、查询改写、路由与结果汇总 |
| Agent 层 | `a2a_server/*.py` | 每个 Agent 独立进程，通过 A2A 协议对外提供 `AgentCard` 与任务处理能力 |
| 工具层 | `mcp_server/*.py` | 以 MCP 工具形式暴露数据库查询/订票能力，供 Agent 调用 |
| 数据层 | `sql/*.sql` + MySQL | 火车票、机票、演唱会票、天气四张核心业务表 |

**端口分配**

| 服务 | 文件 | 端口 | 传输方式 |
| --- | --- | --- | --- |
| 票务查询 MCP Server | `mcp_server/mcp_ticket_server.py` | 8001 | streamable-http |
| 天气查询 MCP Server | `mcp_server/mcp_weather_server.py` | 8002 | streamable-http |
| 票务预定 MCP Server | `mcp_server/mcp_order_server.py` | 8003 | streamable-http |
| 天气查询 Agent | `a2a_server/weather_server.py` | 5005 | A2A HTTP |
| 票务查询 Agent | `a2a_server/ticket_server.py` | 5006 | A2A HTTP |
| 票务预定 Agent | `a2a_server/order_server.py` | 5007 | A2A HTTP |
| Streamlit 网页前端 | `app.py` | 8501（默认） | Web |

---

## 二、项目结构

```
A2A_Based_Multi-Agent_Travel_Assistant/
├── requirements.txt                  # 全量依赖清单（项目级）
└── SmartVoyage/                      # 项目根目录（Python 包）
    ├── README.md                     # 本文档
    ├── config.py                     # 全局配置：LLM、MySQL、日志、意图映射
    ├── create_logger.py              # 日志初始化（控制台 + logs/app.log）
    ├── main_prompts.py               # 所有提示词模板（意图识别 / 天气总结 / 票务总结 / 景点推荐）
    ├── main.py                       # 命令行版主控端（交互循环，支持 quit / cards 命令）
    ├── app.py                        # Streamlit 网页版主控端（左侧对话 + 右侧 AgentCard）
    │
    ├── a2a_server/                   # A2A 协议 Agent 服务端
    │   ├── weather_server.py         # 天气查询 Agent（生成 SQL → 调用 MCP）
    │   ├── ticket_server.py          # 票务查询 Agent（识别 train/flight/concert → 生成 SQL → 调用 MCP）
    │   └── order_server.py           # 票务预定 Agent（先调票务查询 Agent 查余票，再调订票 MCP）
    │
    ├── mcp_server/                   # MCP 工具服务端
    │   ├── mcp_ticket_server.py      # 票务查询工具 query_tickets（基于 TicketService）
    │   ├── mcp_weather_server.py     # 天气查询工具 query_weather（基于 WeatherService）
    │   └── mcp_order_server.py       # 订票工具 order_train / order_flight / order_concert
    │
    ├── query_data/
    │   └── query1.py                 # TicketService：MySQL 查询 + JSON 序列化
    │
    ├── utils/
    │   ├── format.py                 # 日期/Decimal 等类型的 JSON 序列化格式化
    │   └── spider_weather.py         # 和风天气数据采集 + 定时写入 weather_data（每日 16:00）
    │
    ├── sql/
    │   ├── sql_data.sql              # 建库建表脚本（travel_rag 库，4 张业务表）
    │   ├── insert.sql                # 车票示例数据
    │   └── insert2.sql               # 补充示例数据
    │
    ├── test/                         # 各层独立测试脚本
    │   ├── test_weather_mcp_server.py    # 直连天气 MCP Server 测试工具调用
    │   ├── test_weather_agent_server.py  # 直连天气 A2A Agent 测试
    │   ├── test_order_agent_server.py    # 直连票务预定 A2A Agent 测试
    │   ├── weather_api_test.py           # 和风天气 API 连通性测试
    │   └── weather_data_exmple.txt       # 天气接口返回样例（调试参考）
    │
    └── logs/
        └── app.log                   # 运行日志（自动创建）
```

---

## 三、环境要求

| 项目 | 版本 / 说明 |
| --- | --- |
| 操作系统 | Windows 10/11（本机为 PowerShell 5），亦可在 Linux/macOS 运行 |
| Python | 3.11（本机虚拟环境为 3.11，`__pycache__` 为 cpython-311） |
| 虚拟环境 | `d:\Project\LLM\personal_practice\.venvA2A` |
| MySQL | 8.0 及以上，字符集 `utf8mb4` |
| 大模型 | 阿里云百炼 OpenAI 兼容接口，默认模型 `qwen-plus` |
| 天气数据源 | 和风天气 QWeather（`utils/spider_weather.py` 使用） |

> 说明：本项目的虚拟环境已固定在 `d:\Project\LLM\personal_practice\.venvA2A`，后续所有命令都使用该环境下的解释器，避免装到全局 Python。

---

## 四、依赖安装

### 4.1 激活虚拟环境

```powershell
# 方式一：直接激活（推荐）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\Activate.ps1"

# 方式二：不激活，直接用绝对路径调用解释器
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" --version
```

> 若激活时报"禁止运行脚本"，先在当前 PowerShell 窗口执行：
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

### 4.2 安装项目依赖

依赖清单位于项目上一级目录的 `requirements.txt`：

```powershell
# 建议先升级 pip
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m pip install --upgrade pip

# 安装全量依赖（在项目根目录 A2A_Based_Multi-Agent_Travel_Assistant 下执行）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m pip install -r requirements.txt
```

### 4.3 核心依赖版本（当前环境实测）

若只需要跑通核心链路，可单独安装以下关键包：

```powershell
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m pip install ^
  python-a2a==0.5.4 ^
  mcp==1.18.0 ^
  langchain==0.3.26 ^
  langchain-core==0.3.72 ^
  langchain-openai==0.3.28 ^
  langchain-mcp-adapters==0.1.11 ^
  streamlit==1.47.1 ^
  mysql-connector-python==9.4.0 ^
  requests==2.32.4 ^
  schedule==1.2.2 ^
  pytz==2025.2
```

### 4.4 验证依赖是否就绪

```powershell
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -c "import python_a2a, mcp, langchain, streamlit, mysql.connector; print('deps ok')"
```

---

## 五、配置说明

所有配置集中在 `SmartVoyage/config.py` 的 `Config` 类中，主要包含四块：

| 配置项 | 变量名 | 说明 |
| --- | --- | --- |
| 大模型 | `base_url` / `api_key` / `model_name` | OpenAI 兼容接口地址、密钥、模型名（默认 `qwen-plus`） |
| 数据库 | `host` / `user` / `password` / `database` | MySQL 连接信息，默认库名 `travel_rag` |
| 日志 | `log_file` | 日志输出路径 `logs/app.log` |
| 意图映射 | `intent` | 意图 → Agent 名称的映射表 |

意图与 Agent 的对应关系：

```python
intent = {
    "weather":  "WeatherQueryAssistant",   # 天气查询
    "flight":   "TicketQueryAssistant",    # 机票查询
    "train":    "TicketQueryAssistant",    # 火车/高铁查询
    "concert":  "TicketQueryAssistant",    # 演唱会票查询
    "order":    "TicketOrderAssistant"     # 票务预定
}
```

> `attraction`（景点推荐）不走 Agent，由主控端 LLM 直接生成；`out_of_scope` 也由主控端直接回复。

**安全建议**：当前 `config.py` 中模型密钥与数据库密码是硬编码的。建议改为环境变量读取，例如：

```python
import os
self.api_key = os.getenv("DASHSCOPE_API_KEY", "")
self.password = os.getenv("MYSQL_PASSWORD", "")
```

对应设置环境变量：

```powershell
$env:DASHSCOPE_API_KEY = "你的模型密钥"
$env:MYSQL_PASSWORD   = "你的数据库密码"
```

---

## 六、数据库初始化

1. 启动本地 MySQL 服务，确认账号密码与 `config.py` 一致（默认 `root/123456`）。
2. 执行建库建表脚本（会先 `DROP DATABASE travel_rag`，注意不要在生产库执行）：

```powershell
mysql -u root -p < "d:\Project\LLM\personal_practice\A2A_Based_Multi-Agent_Travel_Assistant\SmartVoyage\sql\sql_data.sql"
```

3. 导入示例数据（可选，用于演示查询与订票）：

```powershell
mysql -u root -p travel_rag < "d:\Project\LLM\personal_practice\A2A_Based_Multi-Agent_Travel_Assistant\SmartVoyage\sql\insert.sql"
mysql -u root -p travel_rag < "d:\Project\LLM\personal_practice\A2A_Based_Multi-Agent_Travel_Assistant\SmartVoyage\sql\insert2.sql"
```

4. 天气表数据通过爬虫写入（首次运行会自动建表并立即拉取一次）：

```powershell
cd d:\Project\LLM\personal_practice\A2A_Based_Multi-Agent_Travel_Assistant
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.utils.spider_weather
```

> 该脚本默认只抓取北京、上海、广州、深圳四城 30 天预报，并进入每日 16:00 定时更新循环（前台常驻，Ctrl+C 退出）。

---

## 七、项目启动

### 7.1 关键前提：工作目录

项目内部统一使用 `from SmartVoyage.xxx import ...` 的绝对导入，因此**必须在 `A2A_Based_Multi-Agent_Travel_Assistant` 目录下以模块方式启动**，不能在 `SmartVoyage` 目录内直接 `python main.py`，否则会报 `ModuleNotFoundError`。

```powershell
cd d:\Project\LLM\personal_practice\A2A_Based_Multi-Agent_Travel_Assistant
```

### 7.2 启动顺序（必须按此顺序）

先起 MCP 工具服务 → 再起 A2A Agent → 最后起主控端。因为 Agent 启动后才会注册工具，主控端启动时会去拉取 AgentCard。

**第 1 步：启动三个 MCP Server（各开一个终端窗口）**

```powershell
# 终端 1：票务查询 MCP（8001）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.mcp_server.mcp_ticket_server

# 终端 2：天气查询 MCP（8002）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.mcp_server.mcp_weather_server

# 终端 3：票务预定 MCP（8003）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.mcp_server.mcp_order_server
```

看到 `服务器已启动，请访问 http://127.0.0.1:800x/mcp` 即为成功。

**第 2 步：启动三个 A2A Agent（各开一个终端窗口）**

```powershell
# 终端 4：天气查询 Agent（5005）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.a2a_server.weather_server

# 终端 5：票务查询 Agent（5006）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.a2a_server.ticket_server

# 终端 6：票务预定 Agent（5007）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.a2a_server.order_server
```

启动后会打印服务器名称、描述与技能列表。

**第 3 步：启动主控端（二选一）**

```powershell
# 方式 A：命令行交互版
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.main

# 方式 B：Streamlit 网页版（浏览器访问 http://localhost:8501）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m streamlit run SmartVoyage\app.py
```

### 7.3 命令行版使用说明

| 输入 | 效果 |
| --- | --- |
| 任意问题 | 进入意图识别 → 路由 → 回复流程 |
| `cards` | 重新打印所有 Agent 的卡片信息（技能、描述、地址、状态） |
| `quit` | 退出程序 |
| 空回车 | 跳过 |

### 7.4 前端示例提问

以下问题覆盖系统支持的全部意图类型，并展示多轮对话场景。在命令行或 Streamlit 网页前端直接输入即可。

#### 🔹 单意图问题

| 意图类型 | 示例问题 | 路由目标 |
| --- | --- | --- |
| 天气查询 | `北京明天天气怎么样` | WeatherQueryAssistant |
| 天气查询 | `上海 2026-02-10 到 2026-02-15 有雨吗` | WeatherQueryAssistant |
| 火车票查询 | `西安到北京的火车票 2026-02-04 二等座` | TicketQueryAssistant |
| 火车票查询 | `有没有从广州出发的高铁票` | TicketQueryAssistant |
| 机票查询 | `北京到上海 2026-02-04 的机票` | TicketQueryAssistant |
| 机票查询 | `2026年春节前深圳飞成都的航班` | TicketQueryAssistant |
| 演唱会查询 | `周杰伦演唱会的票还有吗` | TicketQueryAssistant |
| 演唱会查询 | `2026年北京有什么演唱会` | TicketQueryAssistant |
| 订票 | `帮我订一张北京到上海的火车票 2026-02-04` | TicketOrderAssistant |
| 订票 | `订一张明天深圳飞广州的机票` | TicketOrderAssistant |
| 景点推荐 | `北京有什么好玩的景点` | 主控端 LLM 直接生成 |
| 景点推荐 | `推荐几个适合带孩子的三亚景点` | 主控端 LLM 直接生成 |
| 超出范围 | `今天股市怎么样` | 主控端 LLM 回复 |
| 超出范围 | `帮我写一首诗` | 主控端 LLM 回复 |

#### 🔹 多意图组合问题（一条消息同时触发多个 Agent）

```
北京明天天气怎么样，顺便帮我查查北京到上海 2026-02-04 的火车票
上海有什么好玩的地方，再看看明天的天气
帮我订一张西安到北京的火车票，然后推荐几个北京的景点
周杰伦演唱会什么时候？还有北京这周的天气
```

#### 🔹 多轮对话场景（展示上下文理解能力）

**场景一：票务查 → 追问 → 订票**

```
第 1 轮：西安到北京的火车票 2026-02-04 二等座
第 2 轮：那一等座呢？（追问，省略起点终点和日期）
第 3 轮：帮我订一张最便宜的（基于前两轮上下文）
```

**场景二：天气查 → 景点推荐**

```
第 1 轮：北京 2026-02-04 天气怎么样
第 2 轮：那适合穿什么衣服去？（追问，"那"指代北京）
第 3 轮：帮我推荐几个室内景点吧（基于天气情况）
```

**场景三：模糊输入触发追问**

```
第 1 轮：我想订一张火车票（信息不足 → Agent 返回追问消息）
第 2 轮：北京到上海，2026-02-04（补全信息后正式查询）
```

#### 🔹 边界与异常测试

```
月球有什么好玩的（地理位置无效，测试 LLM 容错）
帮我买一张火星的机票（无效地点，测试 Agent 异常处理）
quit（退出命令）
cards（查看所有 Agent 卡片信息）
（直接回车，空输入，应跳过）
```

---

## 八、测试脚本

测试脚本都是"直连某一层"的独立客户端，用于分层排查问题，同样需要在 `A2A_Based_Multi-Agent_Travel_Assistant` 目录下运行，并先启动对应的服务。

```powershell
cd d:\Project\LLM\personal_practice\A2A_Based_Multi-Agent_Travel_Assistant

# 测试天气 MCP Server（需先起 8002）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.test.test_weather_mcp_server

# 测试天气 A2A Agent（需先起 5005 与 8002）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.test.test_weather_agent_server

# 测试票务预定 A2A Agent（需先起 5006、5007、8001、8003）
& "d:\Project\LLM\personal_practice\.venvA2A\Scripts\python.exe" -m SmartVoyage.test.test_order_agent_server
```

> 若 `test` 目录下缺少 `__init__.py` 导致模块方式运行失败，可直接执行文件：
> `& "...\python.exe" SmartVoyage\test\test_weather_mcp_server.py`

---

## 九、请求处理流程（以"订票"为例）

1. 用户在 `main.py` 或 `app.py` 输入问题，写入 `messages` 与 `conversation_history`。
2. `intent_agent()` 调用 LLM，输出结构化 JSON：
   ```json
   {"intents": ["order"], "user_queries": {"order": "预订一张北京到上海 2026-02-04 的火车票"}, "follow_up_message": ""}
   ```
3. `process_user_input()` 根据 `Config.intent` 映射到 `TicketOrderAssistant`。
4. 主控端构造 A2A `Task`，通过 `AgentNetwork.get_agent(...).send_task_async()` 发往 5007。
5. `order_server.py` 先把请求转发给 5006 的票务查询 Agent 查余票。
6. 票务查询 Agent 用 LLM 生成 SQL → 调用 8001 的 MCP 工具 `query_tickets` → 返回余票。
7. 订票 Agent 把"用户问题 + 余票信息"交给 LangChain Tool-Calling Agent，调用 8003 的 `order_train` 等工具完成预定。
8. 结果沿原路返回，主控端整合后输出给用户（天气、票务结果还会再经过一次 LLM 总结）。

---

## 十、常见问题（FAQ）

| 现象 | 可能原因 | 解决办法 |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'SmartVoyage'` | 工作目录不对 | 切到 `A2A_Based_Multi-Agent_Travel_Assistant` 目录，用 `-m SmartVoyage.xxx` 启动 |
| `Connection refused` / Agent 无响应 | Agent 或 MCP 未启动、端口被占 | 按 7.2 顺序启动；用 `netstat -ano \| findstr :5005` 查占用 |
| 意图识别报 `JSONDecodeError` | 模型输出带多余文本 | 代码已做 ```json 清理；可降低 temperature 或换更强的模型 |
| 天气/票务查询返回"未找到数据" | 对应表无数据或日期不匹配 | 先导入 `insert.sql`，或运行 `spider_weather` 拉取天气 |
| 订票 Agent 直接返回追问 | 票务查询未查到余票，`status != completed` | 补充车次/日期/坐席信息，或先向票务表补数据 |
| 日志看不到内容 | 未触发写日志的代码路径 | 查看 `SmartVoyage/logs/app.log` |
| Streamlit 页面空白/样式异常 | 版本差异 | 确认 `streamlit==1.47.1` |

---

## 十一、待完善事项

- `config.py` 中的模型密钥、数据库密码建议迁移到环境变量或 `.env`（当前为演示用硬编码）。
- `mcp_ticket_server.py` 在模块顶层直接调用 `create_ticket_mcp_server()`，缺少 `if __name__ == "__main__":` 保护，被 import 时会立即启动服务，建议补齐。
- `mcp_order_server.py` 的订票工具目前只写日志并返回成功文案，尚未对接真实票务 API 与支付流程。
- `config.py` 中 `url_123`（12306 接口地址）为空，如需实时余票需自行接入。
- 主控端对话历史保存在内存中，重启即丢失，如需多轮持久化可接入数据库或会话存储。