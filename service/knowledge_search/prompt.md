### knowledge_search 服务

当前选中的工具是 `knowledge_search`，它内部调用混合检索 `search` 接口。每次输出 `args` 就是发起一次检索，不要输出工具名。

字段：
- `query`：改写后的检索问题或关键词，应结合最近对话上下文与 effective query；不要为空，不要编造用户没问的内容。
- `domain`：可选知识域；不确定时输出 `null`（会走通用检索并可能触发全库二次召回）。可选值：
  - `brand`：品牌介绍
  - `consulting`：选购指南、选购注意事项
  - `model`：具体型号、参数、价格、型号推荐
  - `repair`：故障排查、维修相关
  - `aftersales`：售后政策、保修、售后联系方式
  - `maintain`：清洁维护、耗材、滤网、滚刷、拖布保养
  - `operation`：首次使用、APP、建图、充电座、操作设置

工具会返回一个 observation JSON，字段含义如下：
- `ok`：本次检索是否成功；`step`、`query`、`domain`：本次检索的轮次、检索问题和限定的知识域（`null` 表示未限定）。
- `full_kb`：本次检索最终是否覆盖全库（`ok=true` 时有意义）。`true` 表示没有限定 `domain`，或者限定 `domain` 后首轮结果不达标、已触发撤域全库二次召回；`false` 表示只在 `domain` 指定的子库内检索。`full_kb` 为 `true` 仍可能没有可用结果。
- `score_kind`：`rerank` 表示经过精排；`dense` 表示精排不可用、使用稠密分数降级。`rerank_degraded` 表示是否发生了精排降级。
- `usable`：可用片段列表，每项包含 `cid` / `file` / `score` / `text`；`usable` 为空表示没有可用证据。
- `dropped_reasons`：候选被过滤的原因；`error`：检索失败时的错误码。
- `n_candidates` / `n_kept`：过滤前候选数与最终保留数。

判断返回内容是否足够支撑用户原始问题（改写后的 effective query / 结合最近上下文的问题）：
- 如果 `usable` 中有能直接支撑问题答复的信息，输出 `answer`（`args` 为 null），只依据这些片段作答，不要编造资料里没有的参数、价格或政策。
- 如果没有命中、片段与问题不相关或信息不足以回答，先改写 `query` 或调整 `domain` 再次检索。`full_kb=true` 仍没有可用结果时，优先更换检索关键词或放宽问题表述，不要重复提交相同的 `query` / `domain`。
- 多次检索仍没有足够证据时，直接输出 `answer` 诚实说明暂未查到，并给出可行的补充条件或建议，不要输出空答案或编造结论。
