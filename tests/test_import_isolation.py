"""确保独立项目不会误 import 外层 clean_robot_agent 的算法模块。"""
import ast
import importlib
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTER_ROOT = (PROJECT_ROOT.parent / "clean_robot_agent").resolve()
# 子项目现在也有自己的 service/ 与 webapp/ 包；外层模块路径由 test_no_loaded_first_party_module_from_outer_root 兜底。
FORBIDDEN_TOP = {"mapper", "gateway", "utils", "function_tools"}


class ImportIsolationTests(unittest.TestCase):
    def test_python_sources_do_not_import_outer_packages(self):
        offenders = []
        for path in PROJECT_ROOT.rglob("*.py"):
            if any(part in (".venv", "__pycache__") for part in path.parts):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    top = name.split(".")[0]
                    if top in FORBIDDEN_TOP:
                        offenders.append("%s: %s" % (path.relative_to(PROJECT_ROOT), name))
        self.assertEqual(offenders, [], "发现外层模块 import：\n" + "\n".join(offenders))

    def test_local_modules_resolve_inside_project(self):
        names = ("common.config", "common.embedding", "common.json_schema",
                 "provider", "provider.types",
                 "trace", "retrieval", "retrieval.hybrid_retriever",
                 "retrieval.hot_ingest",
                 "context", "context.loop_context", "stages", "ops",
                 "app_service", "app_service.chat_service",
                 "app_service.feedback_service",
                 "service", "service.base", "service.find_models",
                 "webapp", "webapp.app")
        for name in names:
            module = importlib.import_module(name)
            file_path = Path(getattr(module, "__file__", "")).resolve()
            self.assertIn(PROJECT_ROOT, file_path.parents,
                          "%s 解析到了项目外：%s" % (name, file_path))

    def test_no_loaded_first_party_module_from_outer_root(self):
        for name, module in list(sys.modules.items()):
            path = getattr(module, "__file__", None)
            if not path:
                continue
            file_path = Path(path).resolve()
            if file_path.is_relative_to(PROJECT_ROOT):
                continue
            if file_path.is_relative_to(OUTER_ROOT):
                self.fail("检测到外层项目模块已加载：%s -> %s" % (name, file_path))


if __name__ == "__main__":
    unittest.main()
