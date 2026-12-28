# clean_robot_agentloop 评测体系


| 轨道 | 模块 | 评什么 | 驱动方式 | 真实模型请求 |
|---|---|---|---|---:|
| 0 契约/编排轨 | `tracks/contract.py` + `tracks/decision_eval.py` | trace 闭集、决策校验器、Stage 链、MainDecision 校验-修复、OpsLoop 参数纠错/直出/末轮拒答/兜底拒答 | 纯规则 + 脚本化 LLM（MockLLMClient）+ 真实 Stage/executor | 0 |
| 1 检索轨 | `tracks/retrieval_eval.py` | `search_knowledge` 的 hit@1/3/5、MRR、领域外无召回 | 本地 embedding(bge-m3) + reranker(bge-reranker-v2-m3) | 0 |
| 2 context 轨 | `tracks/context_eval.py` | DecisionLoop 主决策最终输出：是否通过状态机、是否命中目标状态与目标工具 | OpenRouter NVIDIA 模型，只跑 `DecisionLoopStage` | 1 次/条 |
| 3 参数提取轨 | `tracks/params_eval.py` | 目标工具已定时，OpsLoop 的 `args` 抽取、执行效果、缺参追问 | OpenRouter NVIDIA 模型，只跑 `OpsLoopStage` | 1 次/条 |

## 目录

```text
evals/                     # 评测代码与文档（入库）
├── _harness.py            # 路径/隔离、断言计数、数据集读取、Workflow/trace 驱动
├── _version.py            # 环境指纹（代码/模型/URL/配置/提示词/知识库/数据/评测集）与基线对比
├── _real.py               # 真实模型设施：请求预算、OpenRouter 无重试 transport、静态历史夹具、匹配器
├── run_evals.py           # 聚合入口
└── tracks/                # 各评测轨

data/eval/                 # 评测数据与运行产物（本地，已 gitignore）
├── <track>/golden.jsonl   # 评测集（retrieval / context / params / decision）
├── <track>/baseline.json  # 基线（--save-baseline 写入；旧版转 baseline.prev.json）
└── _runtime/              # 评测期间的隔离 trace/context，不污染真实 data/traces、data/context
```

## 运行

```powershell
# 离线轨（契约自检 + 确定性编排），不调用任何外部模型
.\.venv\Scripts\python.exe -m evals.run_evals

# 全量（检索轨需本地 Ollama bge-m3 + reranker；context/params 轨调 OpenRouter NVIDIA）
.\.venv\Scripts\python.exe -m evals.run_evals --e2e

# 单轨
.\.venv\Scripts\python.exe -m evals.tracks.retrieval_eval --e2e
.\.venv\Scripts\python.exe -m evals.tracks.context_eval --e2e
.\.venv\Scripts\python.exe -m evals.tracks.params_eval --e2e

# 基线（--save-baseline 要求工作区干净；子集不能存基线）
.\.venv\Scripts\python.exe -m evals.tracks.context_eval --e2e --save-baseline
.\.venv\Scripts\python.exe -m evals.tracks.context_eval --e2e --compare
```


## 失败接住与随机干扰处理

真实模型轨把失败分两类，**基础设施抖动不算模型退化**：

| kind | 含义 | 是否进语义回归门 |
|---|---|---|
| `ok` | 期望命中 | — |
| `infra_error` | 传输层/服务失败：`provider_timeout / provider_network / provider_rate_limit / provider_auth / provider_error / missing_*`，含意外的单次守卫拦截 | 否，单列 `infra_error` 计数与基线 `infra` 桶 |
| `model_fail` | 模型输出没接住：`invalid_json / invalid_schema / invalid_state / max_attempts`；参数轨里首轮非法触发单次护栏、或 OpsLoop `max_attempts` | 是（必过条目会红） |
| `tool_fail` | 工具执行异常（`tool_error`） | 是 |
| `semantic_fail` | 状态机合法但状态/目标工具/args/效果与期望不符（含选错分支/工具） | 是 |
| `exception` | 评测或 Stage 抛未预期异常（Loop 已接住并落 `aborted` trace） | 是，暴露出来 |

- Loop 接住方式：每条用例独立 `reset_session`，`trace_store.end_turn(aborted=True)` 兜底；provider 失败由 `LoopProvider` 转 `provider_error`、Stage 走 fallback 拒答并落 `refuse_reason`，不会中断后续用例；单条异常只记该条失败。
- 随机干扰控制：
  1. `temperature` 应为 0（配置非 0 时轨道打印 `[随机] ⚠` 警告）；`max_tokens/timeout` 固定；静态 history 夹具不回放前缀；每条严格 1 次请求。
  2. 超时/429/网络类 `infra_error` 不自动重试（避免吃预算），计入 `infra_errors`、不进必过分母、基线对比单列 `基础设施波动` 桶，不判回归。
  3. 可选 `--repeat N`（1–5，N>1 消耗 N 倍预算、不能存基线）：同一用例重复 N 次观察稳定性；任一次语义失败该条即失败，多次结果不一致标 `unstable` 并在汇总单列。
  4. 离线契约/编排轨用 `DEC-021/022` 脚本化 `{"$error":"provider_timeout"}` 覆盖 DecisionLoop / OpsLoop 的模型传输失败路径，不花真实请求。
  5. 模型/URL/温度/提示词/配置/知识库/评测集全部进基线 env，换模型或改配置时 `--compare` 显式提示。

## 版本快照（写进每条轨的环境与基线）

`evals/_version.py::collect_env` 采集：

| 字段 | 内容 |
|---|---|
| `code` | 短 commit、分支、`clean`（工作区是否干净）、未提交/未跟踪文件清单、dirty diff 短指纹 |
| `model` | `provider / base_url(url) / model / api_key_env`（只记变量名不记密钥）、`temperature / max_tokens / timeout_ms / max_turns / max_search_turns / max_tool_calls / invalid_retries / max_observation_chars / decision_max_attempts / ops_max_turns` |
| `config` | `config/{agent,rag,chroma}.yaml` 逐文件 sha 与组合指纹 + `effective`（loop/context/decision/rag/rerank/chroma 生效值） |
| `prompts` | `prompts/*` 逐文件 sha 与 `raw_fingerprint`；影响系统提示词的契约文件（`common/word_dict.py`、`context/decision.py`、`trace/schema.py`、`service/*/tool.py`、`service/*/schema.py` 等）与 `contract_fingerprint`；**实际渲染结果** `rendered.decision_loop` 与 `rendered.ops_loop[op]`（sha256/chars/max_turns）；三项合成 `fingerprint` |
| `kb` | 知识库目录逐文件 sha256 + `content_fingerprint` + `runtime_version`；热更新版本记录 `schema_v/ts/fingerprint/可复算/chunks`；`index` 是否同步（文件增删改 + 可选的 chunk 数核对） |
| `data` | `data/find_models/models.json`、`data/service_point/service_points.json` 的 sha 与条数 |
| `evalsets` | 各评测集文件、短哈希、条数、数据集 version |
| `eval` | 评测口径覆盖：计划请求数/预算上限/重试关闭/单次调用守卫/静态历史/重复次数等 |
| `runtime` | Python 版本、平台、trace schema 版本、相关环境变量策略（重试/预算/热更新） |

**正式基线要求工作区干净**：`--save-baseline` 遇到未提交/未跟踪改动会拒绝写入；`--compare` 会逐项提示代码、模型参数、URL、配置生效项、提示词、知识库、数据、评测集、评测覆盖的变化，并在工作区不干净时显式警告。

## 数据集与判定口径

### context 轨（`data/eval/context/golden.jsonl`）

```json
{"id":"CTX-021","query":"那它续航多久","history":[{"role":"user","content":"云顶 X2 多少钱"},{"role":"assistant","content":"云顶 X2 参考价 7999 元。"}],"verdict":"pass","expect":{"state":"knowledge_search","op":"knowledge_search","domain":"robot"}}
```

- `expect.state`（或 `state_in`）：期望的 MainDecision 状态机状态（`safety_stop / chitchat / refuse / knowledge_search / execute_ops`）；未通过状态机（`invalid`）直接记问题。
- `expect.op`（或 `op_in`）：目标工具（`knowledge_search / find_models / service_point / null`）。
- 可选 `domain / safety`。
- `verdict=pass` 或 `fixed:true` 进必过回归门；其余通过记 xpass、失败记 xfail。输出汇总：状态机合法率、目标状态命中率、目标工具命中率。

### 参数提取轨（`data/eval/params/golden.jsonl`）

```json
{"id":"PRM-005","op":"service_point","query":"上海有哪些售后网点","verdict":"pass","expect":{"args":{"city":"上海"},"effect":{"city":"上海","n_points":3},"outcome":"reply"}}
```

- `op` 固定目标工具；`history` 用作多轮参数引用的静态夹具。
- `expect.args`：对模型原始 `args` 做 dict 子集匹配（字符串忽略空白/大小写、list 忽略顺序、数字容差）。
- `expect.args_present` / `args_empty` / `args_query_contains_any`：字段存在性、空参/非空、query 关键词。
- `expect.effect`：对工具执行后 `route.ops` 的效果字段做子集匹配（如 `city / district / n_points / models / n_models / total_matched`），用于容忍等价参数写法。
- `expect.outcome`（`reply/answer/error/refuse`）、`direct_reply`、`reply_nonempty`、`branch`（可选）。
- 同样采用 `verdict=pass` / `fixed` 必过、其余 xfail/xpass 的语义。

### 离线轨

- `decision/golden.jsonl`：每行 `turns[] = {q, scripts[], expect}`，`scripts` 为脚本化 LLM 输出（对象自动序列化为 JSON，字符串原样用于非法 JSON 用例），全部硬断言。
- `retrieval/golden.jsonl`：`type=domain/model`（带显式 `domain` 与 `expect_file/expect_keyword`）评 hit@k/MRR；`type=out_of_domain`（`strict` 表示必须零召回）。只有接口失败与严格领域外召回进门禁，逐条 OK/FAIL 作明细与基线。

## 与外层原项目轨道的对应

- 原「意图分类轨 + 操作判别轨」→ 合并为 context 轨（DecisionLoop 一次输出 `domain/safety/ops`）。
- 原「SOP 行为轨 / 部分 context 行为轨」→ 离线契约/编排轨的脚本化场景。
- 原「检索轨」→ 保持，改为直接评测 `retrieval.service.search_knowledge`。
- 原「公共词表 match 轨」→ AgentLoop 无对应模块，取消。
- 原「多轮行为分支轨（branch）」→ 出口行为与工具执行由离线编排轨硬断言覆盖；真实模型侧聚焦主决策状态机/目标工具（context 轨）和参数抽取（参数提取轨）。

## 扩充纪律

- 用例 id 只增不删（`CTX-xxx` / `PRM-xxx` / `DEC-xxx` / `RET-xxx`），新增条目不要改既有 id 的期望。
- 改评测集内容或期望后同步升 `_meta.version`（`evals/_version.py` 的 `evalset` 指纹会变，基线对比会提示）。
- 不为了过门禁改弱断言；真模型抖动大、暂时无法稳定达标的条目不要设 `verdict=pass`。
- 新增真实模型用例必须核对总计划请求数 ≤ 40（契约轨会断言）。
