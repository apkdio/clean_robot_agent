"""内层独立 Flask 服务。"""
from webapp.app import app, create_app

__all__ = ["app", "create_app"]
