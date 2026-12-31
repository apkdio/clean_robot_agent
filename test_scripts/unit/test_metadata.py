"""结构化元数据提取测试：utils/metadata_rules.py 的全部纯规则函数。

覆盖：
  - extract_price_constraint（区间/上限/下限/浮动/中文数字）
  - resolve_budget_filter（预算 → Chroma where，兼容检索侧）
  - extract_price_metadata / extract_publish_date（chunk → metadata）
  - extract_model_info（型号名/系列/参数）
  - format_model_line（全字段 + aspect 维度）
  - extract_model_aspect（属性维度）
  - extract_series（系列名，含映射）
  - _match_model_filter（内存 where 过滤）
  - _cn_to_int（中文数字）
  - enumerate_models 系列过滤（数据依赖，自动跳过）"""
import sys
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(_SCRIPT_DIR)) not in sys.path:   # 项目根：供 utils.* 与 test_scripts._runner 导入
    sys.path.insert(0, os.path.dirname(os.path.dirname(_SCRIPT_DIR)))

from test_scripts._runner import *


class _FakeDoc:
    def __init__(self, content, metadata=None):
        self.page_content = content
        self.metadata = metadata or {}


def _models_ready():
    """型号数据（Chroma / models.pkl 缓存）是否可用。"""
    try:
        from service.metadata_query import get_all_model_records
        return len(get_all_model_records()) > 0
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────
# 1. 价格约束提取
# ──────────────────────────────────────────────────────────────

def test_extract_price_constraint():
    from utils.metadata_rules import extract_price_constraint as f
    # 显式区间（须带价格语境：前缀价格/预算词或尾带货币单位——裸数字区间是日期/时长，R-11）
    _assert_eq(f("1000-2000元"), (1000, 2000), "区间 1000-2000元")
    _assert_eq(f("1000到2000元"), (1000, 2000), "区间 1000到2000元")
    _assert_eq(f("1000~2000元"), (1000, 2000), "区间 1000~2000元")
    _assert_eq(f("预算1000到2000"), (1000, 2000), "区间 前缀预算词（无单位也认）")
    _assert_eq(f("价格3000-4000的机器人"), (3000, 4000), "区间 前缀价格词")
    _assert(f("2024-2025年经历了什么") is None, "年份区间不是价格")
    _assert(f("3-5天能到货吗") is None, "时长区间不是价格")
    # 单一上限
    _assert_eq(f("1000以内"), (None, 1000), "上限 1000以内")
    _assert_eq(f("1000以下"), (None, 1000), "上限 1000以下")
    _assert_eq(f("1000元以内"), (None, 1000), "上限 1000元以内")
    _assert_eq(f("1000块以内"), (None, 1000), "上限 1000块以内")
    # 下限
    _assert_eq(f("1000以上"), (1000, None), "下限 1000以上")
    _assert_eq(f("1000起"), (1000, None), "下限 1000起")
    # 浮动（±500）
    _assert_eq(f("1000左右"), (500, 1500), "浮动 1000左右")
    _assert_eq(f("2000左右"), (1500, 2500), "浮动 2000左右")
    # 中文数字
    _assert_eq(f("一千以内"), (None, 1000), "中文上限 一千以内")
    _assert_eq(f("两千左右"), (1500, 2500), "中文浮动 两千左右")
    _assert_eq(f("三千以上"), (3000, None), "中文下限 三千以上")
    # 「预算 N」没有方向词 → 视为上限
    _assert_eq(f("预算 3000"), (None, 3000), "预算 3000 → 上限")
    _assert_eq(f("预算3000"), (None, 3000), "预算3000 → 上限")
    _assert_eq(f("预算大概是3000"), (None, 3000), "预算大概是3000 → 上限")
    _assert_eq(f("预算 3000 的扫地机器人"), (None, 3000), "带后置名词也能提取")
    # 无效
    _assert(f("不知道") is None, "无预算→None")
    _assert(f("随便") is None, "无关→None")
    _assert(f("") is None, "空串→None")


def test_budget_filter_adapter():
    from service.metadata_query import resolve_budget_filter as f
    _assert_eq(f("1000以内"), {"min_price": {"$lte": 1000}}, "上限→min_price lte")
    _assert_eq(
        f("1000-2000元"),
        {"$and": [{"min_price": {"$lte": 2000}}, {"max_price": {"$gte": 1000}}]},
        "区间→$and 双条件",
    )
    _assert_eq(f("1000以上"), {"max_price": {"$gte": 1000}}, "下限→max_price gte")
    _assert(f("扫地机器人推荐") is None, "无预算→None")


# ──────────────────────────────────────────────────────────────
# 2. chunk → metadata（入库时）
# ──────────────────────────────────────────────────────────────

def test_extract_price_metadata():
    from utils.metadata_rules import extract_price_metadata as f
    _assert_eq(f("参考价：7999"), {"min_price": 7999, "max_price": 7999}, "单价格")
    _assert_eq(f("参考价 899，参考价 1499"), {"min_price": 899, "max_price": 1499}, "多价格取 min/max")
    _assert_eq(f("这个型号没有价格"), {}, "无价格→空 dict")


def test_extract_publish_date():
    from utils.metadata_rules import extract_publish_date as f
    _assert_eq(f("发布时间：2026-09-15"), {"publish_date": 20260915}, "YYYY-MM-DD")
    _assert_eq(f("发布时间：2024年1月1日"), {"publish_date": 20240101}, "中文年月日")
    _assert_eq(f("无日期"), {}, "无日期→空 dict")


# ──────────────────────────────────────────────────────────────
# 3. 型号信息提取 / 格式化
# ──────────────────────────────────────────────────────────────

def test_extract_model_info():
    from utils.metadata_rules import extract_model_info
    text = (
        "1. **不染一尘云顶 X2**\n"
        "   - model_id：BR-X2\n"
        "   - 系列：云顶 X\n"
        "   - 吸力：13500Pa｜导航：LDS激光｜避障：AI双摄\n"
        "   - 参考价：7999\n"
        "   - 发布时间：2026-09-15"
    )
    info = extract_model_info(_FakeDoc(text, {"min_price": 7999}))
    _assert_eq(info["name"], "不染一尘云顶 X2", "name 提取")
    _assert_eq(info["model_id"], "BR-X2", "model_id 提取")
    from utils.metadata_rules import extract_spec_metadata
    _assert("param_model_id" not in extract_spec_metadata(text), "model_id 不进通用规格参数")
    _assert_eq(info["series"], "云顶 X", "series 含空格不截断")
    _assert_eq(info["price"], 7999, "price 来自 metadata")
    _assert_eq(info["suction"], "13500Pa", "suction 提取")
    _assert_eq(info["navigation"], "LDS激光", "navigation 提取")
    _assert_eq(info["obstacle"], "AI双摄", "obstacle 提取")
    _assert_eq(info["publish_date"], "2026-09-15", "publish_date 提取")


def test_format_model_line():
    from utils.metadata_rules import format_model_line
    info = {
        "name": "不染一尘云顶 X2", "series": "云顶 X", "price": 7999,
        "suction": "13500Pa", "navigation": "LDS激光", "obstacle": "AI双摄",
        "publish_date": "2026-09-15",
    }
    full = format_model_line(info)
    _assert_in("云顶 X2", full, "全字段含型号名")
    _assert_in("吸力", full, "全字段含吸力")
    _assert_in("参考价 7999 元", full, "全字段含价格")

    price = format_model_line(info, "价格")
    _assert_in("7999", price, "价格 aspect 含价格")
    _assert_not_in("13500Pa", price, "价格 aspect 不含吸力")

    suction = format_model_line(info, "吸力")
    _assert_in("13500Pa", suction, "吸力 aspect 含吸力")
    _assert_not_in("参考价", suction, "吸力 aspect 不含价格")

    date_line = format_model_line(info, "发布时间")
    _assert_in("2026-09-15", date_line, "发布时间 aspect 含日期")


def test_format_model_line_full_excludes_key_questions():
    from utils.metadata_rules import format_model_line, format_model_line_full
    info = {
        "name": "不染一尘云顶 X2", "series": "云顶 X", "price": 7999,
        "suction": "13500Pa", "navigation": "LDS激光", "obstacle": "AI双摄",
        "publish_date": "2026-09-15", "feature": "2026 年度旗舰",
        "param_续航": "230分钟", "param_拖布": "自清洁拖布",
        "param_常见问法": "静压拖布是什么 | 拖布怎么选",
        "tag_quiet": True,
    }
    full = format_model_line_full(info)
    for part in ("续航：230分钟", "拖布：自清洁拖布", "标签：静音",
                 "特点：2026 年度旗舰", "参考价：7999 元"):
        _assert_in(part, full, "全参数包含 %s" % part)
    _assert_not_in("常见问法", full, "不输出关键问配置")

    short = format_model_line(info)
    _assert_not_in("续航", short, "摘要格式不展开全参数")


def test_extract_model_aspect():
    from utils.metadata_rules import extract_model_aspect as f
    _assert_eq(f("多少钱"), "价格", "多少钱→价格")
    _assert_eq(f("吸力多大"), "吸力", "吸力→吸力")
    _assert_eq(f("什么时候发布"), "发布时间", "什么时候发布→发布时间")
    _assert_eq(f("导航怎么样"), "导航", "导航→导航")
    _assert_eq(f("避障能力如何"), "避障", "避障→避障")
    _assert_eq(f("这款怎么样"), "", "怎么样→无 aspect")
    _assert_eq(f("它和那个有什么区别"), "", "对比→无 aspect")


# ──────────────────────────────────────────────────────────────
# 4. 系列提取 / 中文数字 / 过滤
# ──────────────────────────────────────────────────────────────

def test_series_catalog_from_repo():
    if not _models_ready():
        _skip("无型号数据（Chroma/pkl 缓存缺失）")
    from mapper.models_repo import all_records, series_catalog
    expected = {m.get("series") for m in all_records() if m.get("series")}
    _assert_eq(set(series_catalog()), expected, "系列目录从型号记录派生")


def test_extract_series():
    from service.metadata_query import extract_series as f
    _assert_eq(f("净白 S 系列有什么产品"), "净白 S", "净白 S 系列")
    _assert_eq(f("天工 T 系列有哪些型号"), "天工 T", "天工 T 系列")
    _assert_eq(f("云顶 X 系列推荐"), "云顶 X", "云顶 X 系列")
    _assert_eq(f("净界 P"), "净界 P", "净界 P 不带系列字样")
    _assert_eq(f("净白"), "净白 S", "映射：净白→净白 S")
    _assert_eq(f("云顶"), "云顶 X", "映射：云顶→云顶 X")
    _assert_eq(f("扫地机器人推荐"), "", "无系列→空")


def test_cn_to_int():
    from utils.metadata_rules import _cn_to_int as f
    _assert_eq(f("一千"), 1000, "一千")
    _assert_eq(f("两千"), 2000, "两千")
    _assert_eq(f("三百"), 300, "三百")
    _assert_eq(f("五"), 5, "五")
    _assert_eq(f("十"), 10, "十")
    # 尾数简写（R-09）：「两千五」是 2500 不是 2005，「一万二」是 12000 不是 10002
    _assert_eq(f("两千五"), 2500, "两千五=2500（省略百）")
    _assert_eq(f("一万二"), 12000, "一万二=12000（省略千）")
    _assert_eq(f("三千五"), 3500, "三千五=3500")
    _assert_eq(f("一百五"), 150, "一百五=150（省略十）")
    _assert_eq(f("两千五百"), 2500, "两千五百=2500（带单位不误伤）")
    # 「零」提示跳位：一千零一 = 1001，不是 1100
    _assert_eq(f("一千零一"), 1001, "一千零一=1001（零提示个位）")
    _assert_eq(f("一百零五"), 105, "一百零五=105")
    _assert_eq(f("十五"), 15, "十五")
    _assert_eq(f("一万"), 10000, "一万")


def test_match_model_filter():
    from utils.metadata_rules import _match_model_filter as f
    info = {"name": "X2", "price": 7999, "series": "云顶 X", "publish_date": "2026-09-15"}
    _assert(f(info, {"min_price": {"$lte": 8000}}), "min_price lte 命中")
    _assert(not f(info, {"min_price": {"$lte": 1000}}), "min_price lte 未命中")
    _assert(f(info, {"max_price": {"$gte": 1000}}), "max_price gte 命中")
    _assert(f(info, {"$and": [{"min_price": {"$lte": 8000}}, {"max_price": {"$gte": 1000}}]}), "$and 命中")
    _assert(f(info, {"publish_date": {"$gte": 20260101}}), "publish_date gte 命中")
    _assert(f(info, {"series": "云顶 X"}), "series 命中")
    _assert(not f(info, {"series": "净白 S"}), "series 未命中")
    _assert(f(info, None), "None 过滤全通过")
    _assert(f(info, {}), "空过滤全通过")


def test_enumerate_models_series_filter():
    if not _models_ready():
        _skip("无型号数据（Chroma/pkl 缓存缺失）")
        return
    from service.metadata_query import enumerate_models
    from mapper.models_repo import series_catalog
    expected = {"净白 S": 3, "净界 P": 5, "天工 T": 5, "云顶 X": 3}
    for series, cnt in expected.items():
        models = enumerate_models({"series": series})
        _assert_eq(len(models), cnt, f"{series} 系列应有 {cnt} 个型号")
    for series in series_catalog():
        for m in enumerate_models({"series": series}):
            _assert_eq(m.get("series"), series, f"{m.get('name')} 的 series 应为 {series}")
    _assert_eq(len(enumerate_models({"series": "不存在系列"})), 0, "不存在系列→0 个")


class _FakeCollection:
    """只为 store_fingerprint 造的假 collection：只实现它用到的 get()。"""

    def __init__(self, rows):
        self._rows = rows                      # [(file_name, file_sha256), ...]

    def get(self, where=None, include=None):
        return {"metadatas": [{"file_name": f, "file_sha256": h} for f, h in self._rows]}

    def count(self):
        return len(self._rows)


def test_store_fingerprint_content_sensitive():
    """索引指纹要认内容：条数不变、只改一个文件的正文（改价格/参数/错字）也必须变。"""
    from mapper import vector_store
    real = vector_store.get_vector_store
    base = [("型号.txt", "sha-old"), ("型号.txt", "sha-old"), ("售后.txt", "sha-2")]

    def fp(rows):
        class _S:
            _collection = _FakeCollection(rows)
        vector_store.get_vector_store = lambda: _S()
        return vector_store.store_fingerprint()

    try:
        _assert_eq(fp(base), fp(list(base)), "同一份索引 → 指纹稳定")
        _assert(fp(base) != fp([("型号.txt", "sha-new"), ("型号.txt", "sha-old"), ("售后.txt", "sha-2")]),
                "条数不变、改了一个文件的内容 → 指纹必须变（只看条数会漏）")
        _assert(fp(base) != fp(base[:2]), "少一个 chunk → 指纹变")
        _assert(fp(base) != fp([("改名.txt", "sha-old"), ("型号.txt", "sha-old"), ("售后.txt", "sha-2")]),
                "改文件名 → 指纹变")
    finally:
        vector_store.get_vector_store = real


def test_budget_range_filter_parity():
    """规则 DTO 与旧 Chroma filter 在同一 fixture 下筛出的型号集合一致。"""
    if not _models_ready():
        _skip("无型号数据（Chroma/pkl 缓存缺失）")
    from service.metadata_query import enumerate_models, resolve_budget_filter, resolve_budget_range
    for query in ("1000以内", "1000-2000元", "1000以上"):
        rng = resolve_budget_range(query, allow_llm=False)
        f = resolve_budget_filter(query, allow_llm=False)
        _assert(rng is not None and f is not None, query + " 两种解析都应有结果")
        low, high = rng
        old = {m["name"] for m in enumerate_models(f)}
        new = {m["name"] for m in enumerate_models({"file_name": {"$ne": "__never__"}})
               if (low is None or int(m.get("price") or 0) >= low)
               and (high is None or int(m.get("price") or 0) <= high)}
        _assert_eq(old, new, query + " 的旧 filter / DTO 集合一致")


def test_extract_tag_metadata():
    from utils.metadata_rules import extract_spec_metadata, extract_tag_metadata
    text = ("1. **不染一尘天工 T1 Pro**\n"
            "   - 特点：零缠绕浮动主刷 + 宠物模式\n"
            "   - 标签：养宠友好, 防毛发缠绕\n"
            "   - 参考价：3699")
    tags = extract_tag_metadata(text)
    _assert_eq(tags.get("tag_pet_friendly"), True, "中文标签 → tag_pet_friendly")
    _assert_eq(tags.get("tag_anti_tangle"), True, "多个标签都解析")
    _assert_eq(tags.get("tag_quiet"), False, "未命中的受控标签为 False")
    _assert_eq(extract_tag_metadata("1. **X**\n   - 标签：无").get("tag_pet_friendly"), False,
               "「无」表示明确不打标签")
    _assert_eq(extract_tag_metadata("1. **X**\n   - 标签：不存在").get("tag_pet_friendly"), False,
               "未知标签忽略且不抛异常")
    _assert("param_标签" not in extract_spec_metadata(text), "标签不进通用 param_*")


def test_models_cache_rebuilt_on_content_change():
    """models.pkl 由旧内容生成、正文已改（指纹变）→ 必须重建，不能继续给旧价格。"""
    import pickle
    from service import metadata_query as me
    from mapper import models_repo as mr
    from mapper import vector_store
    real_store, real_path, real_build = (vector_store.get_vector_store, mr._CACHE_FILE,
                                         mr._build_records)
    rel = "temp/models_cache_test.pkl"
    abs_path = os.path.join(os.path.dirname(os.path.dirname(_SCRIPT_DIR)), rel)
    try:
        class _S:
            _collection = _FakeCollection([("型号.txt", "sha-new")])
        vector_store.get_vector_store = lambda: _S()
        mr._CACHE_FILE = rel
        mr._cache["fingerprint"] = None
        mr._cache["records"] = None
        mr._build_records = lambda: [{"name": "新数据", "price": 1}]
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "wb") as f:        # 旧缓存：旧指纹 + 旧价格
            pickle.dump({"schema": 1, "fingerprint": "old-fp",
                         "records": [{"name": "旧数据", "price": 1}]}, f)
        _assert_eq([m["name"] for m in me.get_all_model_records()], ["新数据"], "指纹不符 → 重建，不返回旧缓存")
        with open(abs_path, "rb") as f:
            payload = pickle.load(f)
        _assert_eq(payload.get("fingerprint"), vector_store.store_fingerprint(), "新缓存写入当前指纹")
        _assert_eq(payload.get("schema"), 1, "缓存带 schema，旧格式不会误读")
    finally:
        vector_store.get_vector_store = real_store
        mr._CACHE_FILE = real_path
        mr._build_records = real_build
        mr._cache["fingerprint"] = None
        mr._cache["records"] = None
        if os.path.isfile(abs_path):
            os.remove(abs_path)


TESTS = [
    test_extract_price_constraint,
    test_budget_filter_adapter,
    test_extract_price_metadata,
    test_extract_publish_date,
    test_extract_model_info,
    test_format_model_line,
    test_format_model_line_full_excludes_key_questions,
    test_extract_model_aspect,
    test_series_catalog_from_repo,
    test_extract_series,
    test_budget_range_filter_parity,
    test_extract_tag_metadata,
    test_cn_to_int,
    test_match_model_filter,
    test_enumerate_models_series_filter,
    test_store_fingerprint_content_sensitive,
    test_models_cache_rebuilt_on_content_change,
]


def run():
    reset()
    return run_tests("结构化元数据提取测试（metadata_extractor）", TESTS)


if __name__ == "__main__":
    passed, total, skipped = run()
    sys.exit(0 if passed == total else 1)
