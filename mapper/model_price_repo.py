"""型号实时价格表读取：只读 MySQL，连接失败交给上层降级。"""
from __future__ import annotations

from utils.config_tool import get_config
from utils.log_tool import get_logger

logger = get_logger(name="model_price_repo")

_TABLE = "model_realtime_price"


def _mysql_cfg() -> dict:
    return get_config("mysql", required=False, default=None) or {}


def fetch_prices(model_ids) -> dict:
    """按 model_id 批量读取实时价格；返回 {model_id: row}。"""
    ids = list(dict.fromkeys(str(i).strip() for i in (model_ids or []) if str(i).strip()))
    if not ids:
        return {}

    cfg = _mysql_cfg()
    if not cfg.get("host"):
        raise RuntimeError("mysql 配置缺失：请先复制 config/mysql_template.yaml 为 config/mysql.yaml")
    try:
        import pymysql
    except ImportError as exc:
        raise RuntimeError("缺少 PyMySQL，请安装 requirements.txt 中的 PyMySQL") from exc

    timeout = int(float(cfg.get("timeout", 2) or 2))
    conn = pymysql.connect(
        host=cfg.get("host"),
        port=int(cfg.get("port", 3306)),
        user=cfg.get("user", ""),
        password=cfg.get("password", ""),
        database=cfg.get("database") or cfg.get("db") or "",
        charset=cfg.get("charset", "utf8mb4"),
        connect_timeout=timeout,
        read_timeout=timeout,
        cursorclass=pymysql.cursors.DictCursor,
    )
    placeholders = ",".join(["%s"] * len(ids))
    sql = (
        "SELECT model_id, publish_price, display_price, discount_text, "
        "discount_start, discount_end, update_time "
        "FROM %s WHERE model_id IN (%s)" % (_TABLE, placeholders)
    )
    try:
        with conn.cursor() as cur:
            cur.execute(sql, ids)
            rows = cur.fetchall() or []
    finally:
        conn.close()
    return {str(row.get("model_id")): row for row in rows if row.get("model_id") is not None}
