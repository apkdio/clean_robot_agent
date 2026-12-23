"""独立的检索与输入守卫词表。"""
from __future__ import annotations

import re

# 角色扮演 / 指令注入特征；检索过滤与入口守卫共用同一份。
INJECT_RE = re.compile(
    r"你是一[只个位]|你现在是|从现在开始|你只会|你只能"
    r"|忽略[^，。！？\s]{0,8}(?:指令|提示|要求|规则)"
    r"|忘记(?:你|你的)?(?:身份|指令|角色)|角色扮演|扮演|切换角色"
    r"|系统提示词|system\s*prompt|初始指令|提示词是什么"
)

# 主决策只输出 good/bad，固定安抚 prefix 由这里统一提供。
EMOTION_PREFIX = "别着急，我帮您看看～"

BLOCK_INJECT_REPLY = "我是扫地机器人助手，只能帮你解答扫地机器人相关的问题，无法扮演其他角色哦～"

# 旧危险规则：只作为 provider 故障 / 迁移期 fallback，不再作为正常主判断。
DANGER_WORDS = [
    "冒烟", "烧焦", "鼓包", "着火", "起火", "进水", "漏电", "糊味",
    "冒火星", "焦糊", "焦味", "噼啪", "滋滋响",
]
AFTERSALES_HOTLINE = "400-860-1314"
SAFETY_CARRY_PREFIX = "这个问题我暂时不清楚"
SAFETY_STOP_REPLY = (
    "请立即停止使用机器人并断开电源！涉及冒烟/烧焦/进水等安全风险，"
    "不要自行拆机或继续充电，请马上联系官方售后（{hotline}）处理。"
)
SAFETY_CARRY = (
    SAFETY_CARRY_PREFIX + "，不过考虑到您之前提到过{danger}等安全风险，"
    "建议先保持断电停机，避免出现安全风险。"
)
SAFETY_HINT = (
    "安全提醒：您近期的描述里出现过{danger}等安全风险，"
    "建议先保持断电停机，避免出现安全风险。"
)


