"""型号实时价格：活动窗口解析、enrich 与 trace 概要。"""
import os
import sys
from datetime import datetime, timedelta, timezone

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(_SCRIPT_DIR)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.dirname(_SCRIPT_DIR)))

from test_scripts._runner import *
from utils.model_price import resolve_price, format_price_text


def _row(display=6999, start="2026-12-01T00:00:00+00:00", end="2026-12-20T15:59:59+00:00"):
    return {"model_id": "云顶X2", "publish_price": 7999, "display_price": display,
            "discount_text": "限时优惠500元", "discount_start": start, "discount_end": end}


def test_resolve_price_active_and_expired():
    active = resolve_price(_row(), now=datetime(2026, 12, 10, tzinfo=timezone.utc))
    _assert_eq(active["price"], 6999, "活动有效取 display_price")
    _assert_eq(active["price_type"], "discount", "活动有效类型 discount")
    _assert_eq(active["expired_fallback"], False, "活动有效不是过期回退")
    text = format_price_text(active)
    _assert_in("当前活动价 6999 元", text, "文案含活动价")
    _assert_in("原价 7999 元", text, "文案含原价")
    _assert_in("限时优惠500元", text, "文案含折扣原因")
    _assert_in("2026-12-20", text, "文案含活动截止日")

    expired = resolve_price(_row(), now=datetime(2026, 12, 21, tzinfo=timezone.utc))
    _assert_eq(expired["price"], 7999, "活动过期回退 publish_price")
    _assert_eq(expired["price_type"], "original", "过期类型 original")
    _assert_eq(expired["expired_fallback"], True, "标记过期回退")
    text = format_price_text(expired)
    _assert_eq(text, "参考价 7999 元", "过期只展示参考价")
    _assert_not_in("活动", text, "过期不展示折扣原因")

    boundary = resolve_price(_row(), now=datetime(2026, 12, 20, 15, 59, 59, tzinfo=timezone.utc))
    _assert_eq(boundary["price"], 7999, "now == end 按过期处理")
    future = resolve_price(_row(), now=datetime(2026, 11, 30, tzinfo=timezone.utc))
    _assert_eq(future["price"], 7999, "活动未开始回退原价")
    _assert_eq(future["expired_fallback"], False, "未开始不算过期")


def test_resolve_price_missing_window_falls_back():
    r = resolve_price({"publish_price": 7999, "display_price": 6999})
    _assert_eq(r["price"], 7999, "缺少活动时间不展示活动价")
    _assert_eq(r["price_type"], "original", "无活动类型 original")
    _assert_eq(format_price_text(r), "参考价 7999 元", "回退文案")


def test_resolve_price_normalizes_db_types_for_json():
    from decimal import Decimal

    r = resolve_price({
        "publish_price": Decimal("7999.00"), "display_price": Decimal("7499.00"),
        "discount_text": "活动", "discount_start": datetime(2026, 12, 1, tzinfo=timezone.utc),
        "discount_end": datetime(2026, 12, 31, 15, 59, 59, tzinfo=timezone.utc),
    }, now=datetime(2026, 12, 17, tzinfo=timezone.utc))
    _assert_eq(r["price"], 7499, "DECIMAL 归一为 int")
    _assert_eq(r["publish_price"], 7999, "原价也归一")
    _assert(isinstance(r["discount_end"], str), "活动结束时间归一为字符串")


def test_enrich_models_merges_only_on():
    import service.model_price as mp

    models = [
        {"name": "不染一尘云顶 X2", "price": 7999},
        {"name": "不染一尘天工 T2", "price": 4299},
    ]
    rows = {
        "云顶X2": _row(),
        "天工T2": {"model_id": "天工T2", "publish_price": 4299, "display_price": 3999,
                    "discount_text": "限时优惠300元",
                    "discount_start": "2026-12-01T00:00:00+00:00",
                    "discount_end": "2026-12-20T23:59:59+00:00"},
    }
    saved_mode, saved_fetch = mp.mode, mp.fetch_prices
    mp.mode = lambda: "on"
    mp.fetch_prices = lambda ids: {k: rows[k] for k in ids if k in rows}
    try:
        out = mp.enrich_models(models, now=datetime(2026, 12, 10, tzinfo=timezone.utc), trace=False)
        _assert_eq(out[0]["price"], 6999, "on 模式覆盖活动价")
        _assert_eq(out[0]["price_source"], "mysql", "记录价格来源")
        _assert_eq(out[1]["price"], 3999, "第二款也覆盖")
        mp.mode = lambda: "shadow"
        shadow = mp.enrich_models(models, now=datetime(2026, 12, 10, tzinfo=timezone.utc), trace=False)
        _assert_eq(shadow[0]["price"], 7999, "shadow 不改展示价格")
        _assert_not_in("price_source", shadow[0], "shadow 不写来源字段")
    finally:
        mp.mode, mp.fetch_prices = saved_mode, saved_fetch


def test_model_price_trace_summary():
    from mapper import trace_store
    from service import model_price as mp

    sid = "tracetest-model-price"
    reset_trace(sid)
    saved_mode, saved_fetch = mp.mode, mp.fetch_prices
    mp.mode = lambda: "shadow"
    mp.fetch_prices = lambda ids: {"云顶X2": _row(), "天工T2": {
        "model_id": "天工T2", "publish_price": 4299, "display_price": 3999,
        "discount_text": "限时", "discount_start": "2026-12-01T00:00:00+00:00",
        "discount_end": "2026-12-20T23:59:59+00:00"}}
    try:
        trace_store.begin_turn(sid, "型号价格")
        mp.enrich_models([
            {"name": "不染一尘云顶 X2", "price": 7999},
            {"name": "不染一尘天工 T2", "price": 4299},
        ], now=datetime(2026, 12, 21, tzinfo=timezone.utc))
        trace_store.end_turn(reply="ok")
        rec = read_last_turn(sid)
    finally:
        mp.mode, mp.fetch_prices = saved_mode, saved_fetch
        reset_trace(sid)

    node = next(n for n in (rec.get("path") or []) if n.get("node") == "model_price")
    _assert_eq(node.get("status"), "ok", "model_price 节点状态")
    _assert_eq(node.get("in"), {"model_id": "云顶X2,天工T2"}, "输入只记型号标识")
    out = node.get("out") or {}
    _assert_eq(out.get("requested"), 2, "概要记请求数")
    _assert_eq(out.get("hit"), 2, "概要记命中数")
    _assert_eq(out.get("discount_count"), 0, "有效折扣数")
    _assert_eq(out.get("original_count"), 2, "原价数量")
    _assert_eq(out.get("original_by_expired_count"), 2, "过期活动计入过期回退")
    _assert_eq(out.get("has_fatal_error"), False, "正常查询无致命错误")
    block = rec.get("model_price") or {}
    _assert_eq(block.get("price_counts"),
               {"discount": 0, "original": 2, "original_by_expired": 2},
               "事实块保留嵌套 price_counts")


def test_format_model_line_discount():
    from utils.metadata_rules import format_model_line, format_model_line_full

    info = {"name": "不染一尘云顶 X2", "series": "云顶 X", "price": 6999,
            "publish_price": 7999, "price_type": "discount",
            "discount_text": "限时优惠500元", "discount_end": "2026-12-20T23:59:59+00:00"}
    line = format_model_line(info)
    _assert_in("当前活动价 6999 元", line, "列表摘要使用活动文案")
    _assert_in("原价 7999 元", line, "列表摘要带原价")
    full = format_model_line_full(info)
    _assert_in("当前活动价 6999 元", full, "全量详情使用活动文案")
    _assert_not_in("discount_text", full, "不把内部字段原样输出")


def test_find_models_uses_realtime_price_for_filter():
    import service.model_catalog as mc
    import service.model_price as mp
    from utils.dto.model_query import ModelQueryConstraints, PriceRange

    saved_all, saved_mode, saved_fetch = mc.all_records, mp.mode, mp.fetch_prices
    now = datetime.now(timezone.utc)
    mc.all_records = lambda: [{"name": "不染一尘云顶 X2", "price": 1000, "series": "云顶 X"}]
    mp.mode = lambda: "on"
    mp.fetch_prices = lambda ids: {
        "云顶X2": {"model_id": "云顶X2", "publish_price": 1000, "display_price": 800,
                    "discount_text": "活动",
                    "discount_start": (now - timedelta(days=1)).isoformat(),
                    "discount_end": (now + timedelta(days=1)).isoformat()},
    }
    try:
        r = mc.find_models(ModelQueryConstraints(budget=PriceRange(max=900)))
        _assert_eq(len(r.models), 1, "预算筛选使用实时活动价")
        _assert_eq(r.models[0]["price"], 800, "返回合并后的实时价格")
    finally:
        mc.all_records, mp.mode, mp.fetch_prices = saved_all, saved_mode, saved_fetch


def test_mysql_repo_uses_config_and_batch_query():
    import mapper.model_price_repo as repo

    calls = {}

    class _Cursor:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def execute(self, sql, params):
            calls["sql"], calls["params"] = sql, list(params)
            return 0
        def fetchall(self):
            return [{"model_id": "云顶X2", "publish_price": 7999, "display_price": None,
                     "discount_text": None, "discount_start": None, "discount_end": None,
                     "update_time": None}]

    class _Conn:
        def cursor(self, *args, **kwargs): return _Cursor()
        def close(self): calls["closed"] = True

    class _FakePymysql:
        class cursors:
            DictCursor = object()
        @staticmethod
        def connect(**kwargs):
            calls["connect"] = kwargs
            return _Conn()

    saved_cfg, saved_mod = repo._mysql_cfg, sys.modules.get("pymysql")
    repo._mysql_cfg = lambda: {"host": "db", "port": 3306, "user": "u",
                               "password": "p", "database": "d"}
    sys.modules["pymysql"] = _FakePymysql
    try:
        rows = repo.fetch_prices(["云顶X2", "云顶X2"])
        _assert_eq(list(rows), ["云顶X2"], "按 model_id 去重返回")
        _assert_in("IN (%s)", calls["sql"], "批量 IN 查询")
        _assert_eq(calls["params"], ["云顶X2"], "参数传 model_id")
        _assert_eq(calls["connect"]["database"], "d", "使用 mysql 配置")
    finally:
        repo._mysql_cfg = saved_cfg
        if saved_mod is None:
            sys.modules.pop("pymysql", None)
        else:
            sys.modules["pymysql"] = saved_mod


TESTS = [test_resolve_price_active_and_expired,
         test_resolve_price_missing_window_falls_back,
         test_resolve_price_normalizes_db_types_for_json,
         test_enrich_models_merges_only_on,
         test_model_price_trace_summary,
         test_format_model_line_discount,
         test_find_models_uses_realtime_price_for_filter,
         test_mysql_repo_uses_config_and_batch_query]


def run():
    reset()
    return run_tests("型号实时价格测试", TESTS)


if __name__ == "__main__":
    passed, total, skipped = run()
    sys.exit(0 if passed == total else 1)
