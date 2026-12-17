"""纯规则：chunk 文本 / query → 结构化字段，不访问数据层。"""
from __future__ import annotations

import re
from typing import Dict, Optional

from config.word_dict_config import (
    ASPECT_KEYWORDS as _ASPECT_KEYWORDS,
    BUDGET_BARE_PATTERN as _BUDGET_BARE_PATTERN,
    BUDGET_HINT_RE,
    CN_NUM as _CN_NUM,
    CN_UNIT as _CN_UNIT,
    MODEL_ASPECTS,
    PRICE_PATTERN as _PRICE_PATTERN,
    PRICE_RANGE_PATTERN as _PRICE_RANGE_PATTERN,
    PUBLISH_DATE_PATTERN as _PUBLISH_DATE_PATTERN,
    SPEC_SKIP_KEYS as _SPEC_SKIP_KEYS,
    TAG_CATALOG as _TAG_CATALOG,
)
from utils.date_rules import publish_int
from utils.log_tool import get_logger
from utils.model_price import format_price_text

logger = get_logger(name="metadata_rules")
_BUDGET_HINT_RE = BUDGET_HINT_RE
_TAG_LABEL_TO_ID = {meta["label"]: tag_id for tag_id, meta in _TAG_CATALOG.items()}
_TAG_LINE_RE = re.compile(r"^\s*-\s*标签\s*[:：]\s*(.*)$")
_SPEC_PAIR_RE = re.compile(r"([^：:｜|\-\s][^：:｜|]{0,7})[：:]\s*([^｜|\n]{1,40})")
_SPEC_NUM_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([\u4e00-\u9fffA-Za-z%]{0,4})$")

def extract_price_metadata(text: str) -> Dict:
    """从 chunk 提取最低/最高价，无价格时返回 {}。

    一个 chunk 可能包含多条价格不同的产品，存 min/max 是为了让预算过滤
    能保留「包含任意一款预算内产品」的 chunk。
    """
    prices = [float(m) for m in _PRICE_PATTERN.findall(text)]
    if not prices:
        return {}
    return {"min_price": int(min(prices)), "max_price": int(max(prices))}


def extract_publish_date(text: str) -> Dict:
    """从 chunk 提取发布时间（归一化为 int YYYYMMDD，便于 $gte/$lte 数值比较）。

    识别「发布时间：」后的 2024-01-01 / 2024/1/1 / 2024年1月1日；无则返回 {}。
    """
    m = _PUBLISH_DATE_PATTERN.search(text)
    if not m:
        return {}
    y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
    # 存成 int YYYYMMDD，便于 Chroma 用 $gte/$lte 做数值比较。
    return {"publish_date": int(f"{y}{mo:02d}{d:02d}")}


def _spec_number(value: str):
    """值 → 数值 + 单位中的数字；不是数值则 None。

    """
    m = _SPEC_NUM_RE.match(value.replace(" ", ""))
    if not m:
        return None
    unit = m.group(2)
    has_latin = any(ch.isascii() and ch.isalpha() for ch in unit)
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in unit)
    if has_latin and has_cjk:
        return None
    return float(m.group(1))


def extract_spec_metadata(text: str) -> Dict:
    """从规格行提取通用参数 metadata：param_<键>（原文）+ param_<键>_num（可解析为数值时）。
    """
    out: Dict = {}
    for line in text.split("\n"):
        s = line.strip()
        if not s or ("：" not in s and ":" not in s):
            continue
        if "｜" not in s and "|" not in s and not s.startswith("-"):
            continue
        for key, value in _SPEC_PAIR_RE.findall(s):
            key, value = key.strip(), value.strip()
            if not key or not value or key in _SPEC_SKIP_KEYS:
                continue
            out.setdefault(f"param_{key}", value)
            num = _spec_number(value)
            if num is not None:
                out.setdefault(f"param_{key}_num", num)
    return out


def extract_tag_metadata(text: str) -> Dict:
    """从型号条目的「- 标签：…」行提取受控标签，输出全部 `tag_<id>: True/False`。

    标签只认 TAG_CATALOG 的 id 或中文 label；未知标签告警并忽略。
    「无 / 跳过」表示明确不打标签；整条没有标签行时同样全部为 False。
    """
    out = {f"tag_{tag_id}": False for tag_id in _TAG_CATALOG}
    for line in text.splitlines():
        m = _TAG_LINE_RE.match(line)
        if not m:
            continue
        raw = m.group(1).strip()
        if raw in ("", "无", "无标签", "跳过"):
            continue
        for item in re.split(r"[，,、|/]+", raw):
            item = item.strip()
            if not item:
                continue
            tag_id = item if item in _TAG_CATALOG else _TAG_LABEL_TO_ID.get(item)
            if tag_id is None:
                logger.warning("[Tag] 未登记标签 %r，已忽略", item)
                continue
            out[f"tag_{tag_id}"] = True
    return out


def extract_model_info(doc) -> Dict:
    """从单型号 chunk 提取结构化型号信息（name/series/price/吸力/导航/避障/发布时间）。
    """
    text = doc.page_content

    name = ""
    m = re.search(r"\*\*(.+?)\*\*", text)
    if m:
        name = m.group(1).strip()

    price = doc.metadata.get("min_price")
    if price is None:
        price = doc.metadata.get("price")

    def _field(label: str) -> str:
        mm = re.search(rf"{label}[:：]\s*([^\s｜|，,]+)", text)
        return mm.group(1).strip() if mm else ""

    # 系列名含空格（如「净白 S」），不能用 _field（遇空格就截断成「净白」），单独处理
    def _series() -> str:
        mm = re.search(r"系列[:：]\s*([^\n｜|，,]+)", text)
        return mm.group(1).strip() if mm else ""

    # 特点是整行短语（含空格与加号），同样不能用 _field
    def _feature() -> str:
        mm = re.search(r"特点[:：]\s*([^\n]+)", text)
        return mm.group(1).strip() if mm else ""

    def _model_id() -> str:
        mm = re.search(r"(?:model_id|型号ID)[:：]\s*([^\s｜|，,]+)", text, re.I)
        return mm.group(1).strip() if mm else ""

    return {
        "name": name,
        "model_id": _model_id(),
        "series": _series(),
        "price": price,
        "suction": _field("吸力"),
        "navigation": _field("导航"),
        "obstacle": _field("避障"),
        "publish_date": _field("发布时间"),
        "feature": _feature(),
    }


def format_model_line(info: Dict, aspect: str = None) -> str:
    """把单个型号信息格式化成一行可读文本。
    """
    name = info.get("name", "")
    if aspect:
        if aspect == "价格":
            text = format_price_text(info)
            if text:
                return f"- **{name}**：{text}"
        entry = MODEL_ASPECTS.get(aspect)
        if entry:
            field, fmt = entry
            v = info.get(field)
            v_str = fmt.format(v=v if v not in (None, "") else "未知")
            return f"- **{name}**：{v_str}"

    specs = []
    if info.get("suction"):
        specs.append(f"吸力 {info['suction']}")
    if info.get("navigation"):
        nav = info["navigation"]
        if not nav.endswith("导航"):
            nav += "导航"
        specs.append(nav)
    if info.get("obstacle"):
        specs.append(f"{info['obstacle']}避障")
    spec_str = "、".join(specs)
    line = f"- **{name}**"
    if spec_str:
        line += f"：{spec_str}"
    price_text = format_price_text(info)
    if price_text:
        line += f"，{price_text}"
    if info.get("publish_date") is not None:
        line += f"（发布日期:{info['publish_date']}）"
    return line


def format_models(models, header: str, aspect: str = None) -> str:
    """型号列表 → 回复文本（标题 + 每型号一行）；aspect 非空时只输出该属性维度。

    型号展示是这一层的事：原先放在 service/sops/base，逼得 agent（上层）反向 import SOP（下层）。
    """
    lines = [format_model_line(m, aspect) for m in (models or [])]
    return header + "\n\n" + "\n".join(lines)


# 具体型号详情的字段标签；参数本身遍历 DTO，不在代码里维护第二份参数清单。
_FULL_FIELD_LABELS = {
    "series": "系列",
    "suction": "吸力",
    "navigation": "导航",
    "obstacle": "避障",
    "feature": "特点",
    "price": "参考价",
    "publish_date": "发布时间",
}


def format_model_line_full(info: Dict) -> str:
    """型号详情/对比：遍历 DTO 实际字段输出参数，不输出问法配置。"""
    info = info or {}
    name = info.get("name", "")
    lines = [f"- **{name}**"]
    seen = set()
    internal = {"model_id", "publish_price", "price_type", "discount_text",
                "discount_end", "expired_fallback", "price_source"}
    for key, value in info.items():
        if key == "name" or key in internal or value in (None, ""):
            continue
        if key.startswith("tag_"):
            continue
        if key in _FULL_FIELD_LABELS:
            label = _FULL_FIELD_LABELS[key]
        elif key.startswith("param_"):
            if key.endswith("_num"):
                continue
            label = key[len("param_"):]
            if label in _SPEC_SKIP_KEYS:
                continue
        else:
            continue
        if label in seen:
            continue
        seen.add(label)
        if key == "price" and info.get("price_type") == "discount":
            lines.append("  - " + format_price_text(info))
        elif key == "price":
            lines.append("  - 参考价：%s 元" % value)
        else:
            lines.append(f"  - {label}：{value}")

    tag_labels = [
        meta["label"] for tag_id, meta in _TAG_CATALOG.items()
        if info.get(f"tag_{tag_id}")
    ]
    if tag_labels:
        lines.append("  - 标签：%s" % "、".join(tag_labels))
    return "\n".join(lines)


def format_models_full(models, header: str) -> str:
    """具体型号详情/对比：每款输出全部可用参数。"""
    return header + "\n\n" + "\n\n".join(format_model_line_full(m) for m in (models or []))


def extract_model_aspect(query: str) -> str:
    """从 query 规则提取型号属性维度（确定性，不依赖 LLM）。
    """
    for kw, aspect in _ASPECT_KEYWORDS:
        if kw in query:
            return aspect
    return ""


def _match_model_filter(info: Dict, f: dict) -> bool:
    """判断型号 info 是否满足 Chroma 风格的 where 过滤（内存过滤）。
    """
    if not f:
        return True
    if "$and" in f:
        return all(_match_model_filter(info, sub) for sub in f["$and"])
    for key, cond in f.items():
        if key.startswith("$") or key == "file_name":
            continue
        if key in ("min_price", "max_price", "price"):
            val = info.get("price")
        elif key == "publish_date":
            val = publish_int(info.get("publish_date")) or None
        else:
            val = info.get(key)
        if val is None:
            return False
        if isinstance(cond, dict):
            if "$lte" in cond and not (val <= cond["$lte"]):
                return False
            if "$gte" in cond and not (val >= cond["$gte"]):
                return False
            if "$eq" in cond and val != cond["$eq"]:
                return False
        else:
            if val != cond:
                return False
    return True


def _cn_to_int(s: str) -> Optional[int]:
    """把简单中文数字（'一千' / '两千五'）转成 int。

    尾部裸数字的两种读法：「两千五」＝2500（省略了百）、「一千零一」＝1001（零提示跳位）——
    用「单位后是否出现过零」区分：有零按个位补零读，无零按省略单位读（乘上一单位 ÷ 10）。
    """
    total = section = number = 0
    last_unit = 0
    trailing_zero = False
    for ch in s:
        if ch in _CN_NUM:
            if _CN_NUM[ch] == 0:
                trailing_zero = True
                continue
            number = _CN_NUM[ch]
        elif ch in _CN_UNIT:
            unit = _CN_UNIT[ch]
            if number == 0:
                number = 1
            section += number * unit
            last_unit = unit
            number = 0
            trailing_zero = False
        else:
            return None
    if number and last_unit >= 10 and not trailing_zero:
        number = number * (last_unit // 10)
    return total + section + number


def extract_price_constraint(query: str) -> Optional[tuple]:
    """从 query 提取价格约束，返回 (min_price, max_price) 元组，未命中返回 None。
    """
    # 1. 显式区间（两分支：前缀价格词 → 组1/2；尾带货币单位 → 组3/4）
    m = _PRICE_RANGE_PATTERN.search(query)
    if m:
        lo, hi = (m.group(1), m.group(2)) if m.group(1) is not None else (m.group(3), m.group(4))
        return (int(float(lo)), int(float(hi)))

    # 2. 上限（以内/以下）
    m = re.search(r"(\d+)\s*(?:元|块|块钱)?\s*(?:以内|以下|之内)", query)
    if m:
        return (None, int(m.group(1)))
    m = re.search(r"([零一二两三四五六七八九十百千万]+)\s*(?:以内|以下|之内)", query)
    if m:
        v = _cn_to_int(m.group(1))
        if v is not None:
            return (None, v)

    # 3. 下限（以上/起）
    m = re.search(r"(\d+)\s*(?:元|块|块钱)?\s*(?:以上|起)", query)
    if m:
        return (int(m.group(1)), None)
    m = re.search(r"([零一二两三四五六七八九十百千万]+)\s*(?:以上|起)", query)
    if m:
        v = _cn_to_int(m.group(1))
        if v is not None:
            return (v, None)

    # 4. 浮动（左右 ±500）
    m = re.search(r"(\d+)\s*(?:元|块|块钱)?\s*左右", query)
    if m:
        v = int(m.group(1))
        return (max(0, v - 500), v + 500)
    m = re.search(r"([零一二两三四五六七八九十百千万]+)\s*左右", query)
    if m:
        v = _cn_to_int(m.group(1))
        if v is not None:
            return (max(0, v - 500), v + 500)

    # 5. 口语尾音：「2000吧」「3000呢」→ 同“左右”按 ±500 浮动。
    #    要求语气词紧跟在数字（可带单位）之后、且数字至少三位——避免"保修 2 年吧"这类误判
    m = re.search(r"(\d{3,})\s*(?:元|块|块钱)?\s*[吧呢啊呀](?![0-9])", query)
    if m:
        v = int(m.group(1))
        return (max(0, v - 500), v + 500)

    # 6. 「预算 3000」这类没有方向词的 → 视为上限（说"预算 3000"＝愿意花到 3000）
    m = _BUDGET_BARE_PATTERN.search(query)
    if m:
        return (None, int(m.group(1)))

    return None


def _range_to_filter(low: Optional[int], high: Optional[int]) -> Optional[Dict]:
    """预算上下限 → 兼容 Chroma 的 where；空约束返回 None。"""
    conditions = []
    if high is not None:
        conditions.append({"min_price": {"$lte": high}})
    if low is not None:
        conditions.append({"max_price": {"$gte": low}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def budget_args_to_range(args: Dict) -> Optional[tuple]:
    """把 LLM 返回的 {budget_max} 转成 (None, max)；无效预算返回 None。"""
    if not args:
        return None

    max_val = args.get("budget_max")
    if max_val is None:
        return None

    try:
        max_val = int(max_val)
    except (TypeError, ValueError):
        return None

    if max_val <= 0:
        return None
    return None, max_val
