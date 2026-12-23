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
├── retrieval/       # search 工具、filter、hybrid retriever、rerank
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

## Trace 报告

```powershell
.\.venv\Scripts\python.exe -m trace.report --session <session_id>
```
