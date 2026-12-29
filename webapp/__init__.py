"""内层独立 Flask 服务。"""
from webapp.app import create_app


def __getattr__(name: str):
    if name == "app":
        from webapp import app as _app_module
        return _app_module.app
    raise AttributeError(name)


__all__ = ["app", "create_app"]
