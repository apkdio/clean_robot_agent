### find_models 服务

仅在 domain=robot 且用户明确要按条件筛选、推荐或列出型号时选择 `ops.name="find_models"`。args 只放用户明确表达或能从上下文确定的约束，**args 不能为空**（只要非空就有对应查询场景）；如果用户完全没有提供任何可查询条件，不要强行调用 find_models，应先向用户确认预算或偏好等关键条件。不要编造型号、参数、预算或标签。

字段：
- `budget_min` / `budget_max`：购机预算下限/上限，数字（单位元）。「3000 以内/以下」→ `budget_max: 3000`；「3000 以上/起」→ `budget_min: 3000`；「1000 到 2000」→ `budget_min: 1000, budget_max: 2000`。
- `publish_start` / `publish_end`：明确起止发布日期用 YYYYMMDD 整数；相对或自然时间段（如「最近半年」「2025年」）改用 `publish_range` 输出原话，交给执行器解析。
- `model`：用户点名的具体型号名，多个用逗号分隔（如 `"云顶 X2,净白 S1"`）；不要把系列名当型号。
- `series`：明确的系列名（如 `"云顶 X系列"`）；只有系列约束时才填。
- `params`：规格条件数组，元素 `{key, op, value}`；`op` 只能是 `含` / `=` / `>=` / `<=`。只有用户明确提到且可判断的规格才填，不确定就省略。
- `scope`：相对上一轮推荐结果的追问，可选 `cheaper`（更便宜）、`pricier`（更贵）、`newer`（更新）、`older`（发布更早）；可同时指定多个，如 `["cheaper","newer"]`。
- `tags`：受控特点标签，可选 `pet_friendly`（养宠友好/宠物）、`anti_tangle`（防毛发缠绕）、`wood_floor`（适合木地板）、`quiet`（静音）、`auto_dust`（自动集尘）；用户提到相关需求才填。
- `sort_by`：排序字段，常用 `price`（价格）或 `publish_date`（发布时间）；`order` 为 `asc` / `desc`；`limit` 为返回条数（1–50）。**`order` 和 `limit` 必须同时出现或同时省略**，不能只给其中一个。
- 用户只问「最贵 / 最便宜 / 最新发布」时用 `sort_by + order + limit: 1`；问「有哪些型号 / 型号清单」时可用 `order: "desc", limit: 20`。
- 追问「比刚才更便宜/更新」时填 `scope`，不要自己写筛选后的型号名。

示例：
- 「3000以内适合养宠的」→ `{"budget_max":3000,"tags":["pet_friendly"]}`
- 「比刚才那款再便宜点的」→ `{"scope":["cheaper"]}`
- 「2025年发布的有哪些」→ `{"publish_range":"2025年","order":"desc","limit":20}`
