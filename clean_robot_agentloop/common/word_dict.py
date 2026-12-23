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

