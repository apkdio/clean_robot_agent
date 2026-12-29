"""Trace 与反馈契约闭集：不依赖业务词表，供写入/读取/前端共用。"""
from __future__ import annotations

# 只存键不存文案：改 label 不用动前端与读写侧；新增一类请追加在 other 之前。
FEEDBACK_REASONS = [
    {"key": "retrieval_miss", "label": "没找到/召回错", "layer": "检索侧（阈值、改写、域路由）"},
    {"key": "kb_gap", "label": "知识库没有", "layer": "输入端 → 补知识库"},
    {"key": "wrong_route", "label": "答非所问", "layer": "前置判断（意图、规则）"},
    {"key": "wrong_content", "label": "答错了", "layer": "生成、校验"},
    {"key": "incomplete", "label": "答得不全", "layer": "检索宽度、生成"},
    {"key": "verbose_format", "label": "太啰嗦/格式乱", "layer": "生成 prompt"},
    {"key": "other", "label": "其他", "layer": "待聚类（配合补充说明）"},
]
FEEDBACK_REASON_KEYS = tuple(r["key"] for r in FEEDBACK_REASONS)
FEEDBACK_REASON_LABELS = {r["key"]: r["label"] for r in FEEDBACK_REASONS}
FEEDBACK_REASON_LAYERS = {r["key"]: r["layer"] for r in FEEDBACK_REASONS}

# 行为闭集：[Behavior] tag → 本轮唯一出口。评测轨与 trace 的 branch 共用这一张表。
BEHAVIOR_BY_TAG = {
    "stop_use_safety": "safety_alert",
    "carry_safety": "safety_carry",
    "refuse_offtopic": "refuse",
    "no_answer_fallback": "no_answer_fallback",
    "structured_answer": "structured",
    "retrieve_answer": "answer",
    "chitchat": "chitchat",
    "ask_clarify": "clarify",
    # 下面四个不折算成别的行为：出现即说明这一轮走了流程，不该被任何期望值悄悄满足。
    "start_sop": "start_sop",
    "sop_step": "sop_step",
    "exit_sop": "exit_sop",
    "block_inject": "block_inject",
}

# trace 路径节点 → 渲染名；新增节点必须先登记（契约测试断言 path[].node 在表内）。
TRACE_NODE_LABELS = {
    "route.inject": "注入检测",
    "route.danger": "危险现象",
    "route.emotion": "情绪安抚",
    "route.intent": "意图分类",
    "sop.active": "活跃 SOP",
    "sop.exit": "退出 SOP（继续处理原句）",
    "clarify": "澄清分派",
    "clarify.open": "开澄清",
    "sop.step_error": "SOP 步骤异常",
    "sop.symptom": "症状映射",
    "sop.step": "SOP 步骤",
    "sop.retrieve": "SOP 检索",
    "sop.enter_gate": "进入门入口",
    "sop.reenter": "重答重开 SOP",
    "ops.clarify": "操作澄清",
    "guard.safety_carry": "安全承接",
    "guard.safety_hint": "安全提醒",
    "find_models": "型号筛选",
    "guard.refuse": "域外拒答门",
    "followup": "追问筛选",
    "model_price": "实时价格",
    "model_query": "选购/型号查询",
    "series_query": "系列枚举",
    "service_point": "售后网点",
    "sop.match": "SOP 触发",
    "sop.gate": "进入确认门",
    "rewrite": "query 改写",
    "date": "日期解析",
    "filter": "结构化筛选",
    "retrieve": "向量检索",
    "generate": "LLM 生成",
    "answer.verify": "答案校验",
    "stage.normalize": "阶段：入口归一化",
    "stage.inject": "阶段：注入检测",
    "stage.danger": "阶段：危险拦截",
    "stage.record_user": "阶段：记录用户消息",
    "stage.emotion": "阶段：情绪安抚",
    "stage.clarify": "阶段：待澄清",
    "stage.sop": "阶段：活跃 SOP",
    "stage.sop_retry": "阶段：重答重开 SOP",
    "stage.intent": "阶段：意图分类",
    "stage.safety_carry": "阶段：安全承接",
    "stage.other_downgrade": "阶段：other 降级",
    "stage.ops_decide": "阶段：操作判别",
    "stage.ops_clarify": "阶段：操作澄清",
    "stage.ops_dispatch": "阶段：操作派发",
    "stage.intent_exit": "阶段：意图出口",
    "stage.retrieve": "阶段：检索",
    "stage.generate": "阶段：生成",
}

# 节点状态：ok=执行 / hit=命中并出口 / skipped=走到但未执行 / degraded=降级执行 / error=异常
TRACE_NODE_STATUSES = ("ok", "hit", "skipped", "degraded", "error", "miss")
