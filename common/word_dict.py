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
REFUSE_REPLY = "抱歉，我主要帮你解答扫地机器人的选购、使用和售后问题，这个问题我暂时无法处理～"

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

# 知识域 → 知识库文件名（data/knowledge/ 下的 basename，与 chunk 的 file_name 一致）。
DOMAIN_FILES = {
    "brand": ["不染一尘品牌介绍.txt"],
    "consulting": ["不染一尘选购指南.txt"],
    "model": ["不染一尘具体型号.txt"],
    "repair": ["不染一尘常见维修问题.txt"],
    "aftersales": ["不染一尘售后服务.txt"],
    "maintain": ["不染一尘常见维修问题.txt"],
    "operation": ["不染一尘机器人操作指南.txt"],
}
DOMAIN_MAP = {name: files[0] for name, files in DOMAIN_FILES.items()}


def domain_files_of(name: str) -> list[str]:
    """域 key 或主文件名 → 该域包含的文件列表；未知名字按文件名原样返回。"""
    if name in DOMAIN_FILES:
        return list(DOMAIN_FILES[name])
    for files in DOMAIN_FILES.values():
        if files and files[0] == name:
            return list(files)
    return [name]


def domain_filter(name: str):
    """域 → 检索 where 过滤条件；多文件域用 $in。"""
    files = domain_files_of(name)
    return files[0] if len(files) == 1 else {"$in": files}


def validate_knowledge_domains(data_dir: str) -> list[str]:
    """启动自检：域指向的文件缺失、目录里未被认领的文件。"""
    import os

    if not os.path.isdir(data_dir):
        return ["知识库目录不存在：%s" % data_dir]
    on_disk = {f for f in os.listdir(data_dir) if os.path.isfile(os.path.join(data_dir, f))}
    problems, claimed = [], set()
    for domain, files in DOMAIN_FILES.items():
        for f in files:
            claimed.add(f)
            if f not in on_disk:
                problems.append("域 %s 指向的文件不存在：%s" % (domain, f))
    for f in sorted(on_disk - claimed):
        problems.append("目录里的文件没有被任何域认领：%s" % f)
    return problems


# 反馈条原因枚举（与页面 feedback_reasons 对齐）。
FEEDBACK_REASONS = [
    {"key": "retrieval_miss", "label": "没找到/召回错", "layer": "检索侧（阈值、改写、域路由）"},
    {"key": "kb_gap", "label": "知识库没有", "layer": "输入端 → 补知识库"},
    {"key": "wrong_route", "label": "答非所问", "layer": "前置判断（意图、规则）"},
    {"key": "wrong_content", "label": "答错了", "layer": "生成、校验"},
    {"key": "incomplete", "label": "答得不全", "layer": "检索宽度、生成"},
    {"key": "verbose_format", "label": "太啰嗦/格式乱", "layer": "生成 prompt"},
    {"key": "other", "label": "其他", "layer": "待聚类（配合补充说明）"},
]
FEEDBACK_REASON_KEYS = tuple(item["key"] for item in FEEDBACK_REASONS)


