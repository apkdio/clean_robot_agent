# clean_robot_agentloop

独立于外层 `clean_robot_agent` 算法版本的 AgentLoop 项目。


## 目录结构

```text
clean_robot_agentloop/
├── config/          # agent / rag / chroma 配置
├── common/          # 配置、日志、词表、embedding
├── provider/        # LoopProvider、PhaseSpec、OpenRouter 传输层
├── context/         # 上下文管理
├── stages/          # AgentLoop / Retrieval / Generation Stage
├── retrieval/       # 入库、search 工具、filter、hybrid retriever、rerank、search_knowledge
├── trace/           # Trace v5 读写、events/chunks 旁路、report
└── tests/           # 单元测试
```

## 环境

```powershell
cd D:\clean_robot_agent\clean_robot_agentloop
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 知识入库

```powershell
.\.venv\Scripts\python.exe -m retrieval.ingest
.\.venv\Scripts\python.exe -m retrieval.ingest --reset
```

源文档在 `data/knowledge/`（当前仅支持 `.txt`），向量库写入 `data/vector_store/`；
同一文件按 sha256 跳过未变更、内容变更时替换旧 chunk。

## 检索接口

```python
from retrieval import search_knowledge

result = search_knowledge("云顶 X2 价格", domain="model")
```

`result.full_kb` 标识本次是否触发撤域全库二次召回，`result.score_kind` 为 `rerank` 或 `dense`（精排降级）。

## Trace 报告

```powershell
.\.venv\Scripts\python.exe -m trace.report --session <session_id>
```
