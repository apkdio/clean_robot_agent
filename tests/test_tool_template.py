import unittest

from common.prompts import placeholders, render_text
from ops.base import OpError
from service import (
    SERVICE_MANIFEST,
    ToolContractError,
    bootstrap_services,
    get_service_spec,
    get_service_tool,
    render_tool_menu,
    validate_service_registry,
    validate_service_tools,
)
from service.base import ToolField, ToolTemplate


class _NoArgsTool(ToolTemplate):
    name = "no_args_tool"
    display_name = "无参工具"
    menu_description = "无需入参和返回的测试工具"
    usage = "这是一个无需入参、无返回的工具。"
    args_schema = {}
    args_fields = ()
    return_mode = "null"
    return_form = ""
    return_fields = ()


class _BadArgsTool(ToolTemplate):
    name = "bad_args_tool"
    display_name = "坏工具"
    menu_description = "字段不一致"
    usage = "测试。"
    args_schema = {
        "type": "object",
        "required": ["query"],
        "properties": {"query": {"type": "string"}},
    }
    args_fields = ()
    return_mode = "text"
    return_form = "文本"
    return_fields = (ToolField("text", "string", True, "结果"),)


class ToolTemplateTests(unittest.TestCase):
    def test_all_service_tools_validate_and_render_contract(self):
        validate_service_tools()
        for name in ("knowledge_search", "find_models", "service_point"):
            tool = get_service_tool(name)
            self.assertIsNotNone(tool)
            self.assertEqual(tool.validate(), [])
            prompt = tool.render()
            for heading in ("### 服务名称", "### 使用说明", "### 入参",
                            "### 入参说明", "### 预期返回形式",
                            "### 返回参数解释"):
                self.assertIn(heading, prompt)
            spec = get_service_spec(name)
            self.assertEqual(spec["prompt"], prompt)
            self.assertEqual(spec["args_schema"], tool.args_schema)

    def test_no_args_and_null_return_are_explicit(self):
        prompt = _NoArgsTool.render()
        self.assertIn("Args 传 null", prompt)
        self.assertIn("返回为 null", prompt)
        self.assertIn("### 入参说明", prompt)
        self.assertIn("### 返回参数解释", prompt)

    def test_validate_rejects_schema_field_mismatch(self):
        errors = _BadArgsTool.validate()
        self.assertTrue(any("args 字段不一致" in e for e in errors), errors)
        with self.assertRaises(ToolContractError):
            _BadArgsTool.render()

    def test_render_tool_menu_uses_registry_descriptions(self):
        menu = render_tool_menu(["knowledge_search", "service_point"])
        self.assertIn("- knowledge_search：", menu)
        self.assertIn("常规产品使用", menu)
        self.assertIn("- service_point：", menu)
        self.assertNotIn("find_models", menu)

    def test_service_manifest_bootstrap_and_consistency_check(self):
        from ops import get_executor

        bootstrap_services()
        names = {"knowledge_search", "find_models", "service_point"}
        self.assertEqual(set(SERVICE_MANIFEST), names)
        for name, tool in SERVICE_MANIFEST.items():
            self.assertIs(tool.run, tool.executor)
            self.assertIs(get_executor(name), tool.run)
            spec = get_service_spec(name)
            self.assertIs(spec["run"], tool.run)
            self.assertIs(spec["executor"], tool.run)
        validate_service_registry(["knowledge_search", "find_models", "service_point"])
        with self.assertRaises(ToolContractError):
            validate_service_registry(["knowledge_search"])
        with self.assertRaises(ToolContractError):
            validate_service_registry([
                "knowledge_search", "find_models", "service_point", "extra",
            ])

    def test_tool_run_workflow_order_and_short_circuit(self):
        from ops.base import OpReply

        calls = []

        class _DemoTool(ToolTemplate):
            name = "demo_workflow_tool"
            display_name = "演示工具"
            menu_description = "验证 _run 小 workflow"
            usage = "演示。"
            args_schema = {
                "type": "object",
                "required": ["query"],
                "additionalProperties": False,
                "properties": {"query": {"type": "string", "minLength": 1}},
            }
            args_fields = (ToolField("query", "string", True, "检索词"),)
            return_mode = "text"
            return_form = "文本"
            return_fields = (ToolField("text", "string", True, "结果"),)

            @classmethod
            def normalize_args(cls, args, ctx=None):
                calls.append(("normalize", dict(args)))
                data = dict(args)
                if isinstance(data.get("query"), str):
                    data["query"] = data["query"].strip()
                return data

            @classmethod
            def validate_business_args(cls, args, ctx=None):
                calls.append(("business", dict(args)))
                if args["query"] == "forbidden":
                    return OpError(code="invalid_args", message="forbidden", retryable=True)
                return args

            @classmethod
            def on_validation_error(cls, error, ctx=None):
                calls.append(("on_validation_error", error.code))
                return error

            @classmethod
            def execute(cls, ctx, args, **kwargs):
                calls.append(("execute", dict(args)))
                return OpReply(text="ok:" + args["query"])

        bad = _DemoTool.run(None, {"query": "forbidden"})
        self.assertIsInstance(bad, OpError)
        self.assertEqual(calls, [
            ("normalize", {"query": "forbidden"}),
            ("business", {"query": "forbidden"}),
            ("on_validation_error", "invalid_args"),
        ])

        calls.clear()
        good = _DemoTool.run(None, {"query": "  云顶 X2  "})
        self.assertIsInstance(good, OpReply)
        self.assertEqual(good.text, "ok:云顶 X2")
        self.assertEqual(calls, [
            ("normalize", {"query": "  云顶 X2  "}),
            ("business", {"query": "云顶 X2"}),
            ("execute", {"query": "云顶 X2"}),
        ])

    def test_runtime_validate_args_pipeline_across_services(self):
        fm = get_service_tool("find_models")
        ks = get_service_tool("knowledge_search")
        sp = get_service_tool("service_point")

        ok_fm = fm.validate_args({"budget": "3000元", "tags": "养宠"})
        self.assertEqual(ok_fm, {"budget_max": 3000, "tags": ["pet_friendly"]})
        for bad in (
            {"budget_max": 3000, "order": "desc", "limit": 99},
            {"order": "desc", "limit": 5},
            {"publish_range": "很久以前"},
            {"publish_start": 20260231},
            {"params": [{"key": "吸力", "op": ">=", "value": "很强"}]},
        ):
            bad_fm = fm.validate_args(bad)
            self.assertIsInstance(bad_fm, OpError)
            self.assertEqual(bad_fm.code, "invalid_args")

        ok_ks = ks.validate_args({"query": "  云顶 X2 价格  ", "domain": ""})
        self.assertEqual(ok_ks, {"query": "云顶 X2 价格", "domain": None})
        bad_ks = ks.validate_args({"query": "云顶 X2", "domain": "invalid_domain"})
        self.assertIsInstance(bad_ks, OpError)
        self.assertEqual(bad_ks.code, "invalid_args")
        self.assertIn("brand", bad_ks.message)

        ok_sp = sp.validate_args({"city": " 上海 "})
        self.assertEqual(ok_sp, {"city": "上海"})
        missing_sp = sp.validate_args({})
        self.assertIsInstance(missing_sp, OpError)
        self.assertEqual(missing_sp.code, "missing_city")
        extra_sp = sp.validate_args({"city": "上海", "unknown": 1})
        self.assertIsInstance(extra_sp, OpError)
        self.assertEqual(extra_sp.code, "invalid_args")


class PromptTemplateTests(unittest.TestCase):
    def test_dollar_placeholders_and_escaping(self):
        text = "工具：$tool\n价格：$$99 ${name}"
        self.assertEqual(placeholders(text), {"tool", "name"})
        rendered = render_text("t", text, {"tool": "检索", "name": "客服"})
        self.assertEqual(rendered, "工具：检索\n价格：$99 客服")
        with self.assertRaises(ValueError):
            render_text("t", text, {"tool": "检索"})
        with self.assertRaises(ValueError):
            render_text("t", text, {"tool": "检索", "name": "客服", "extra": "x"})

    def test_empty_placeholder_values_render_as_none(self):
        text = "tool=$tool; skill=$skill; count=$count"
        rendered = render_text("t", text, {
            "tool": "", "skill": None, "count": 3,
        })
        self.assertEqual(rendered, "tool=无; skill=无; count=3")

    def test_main_and_ops_templates_render_without_dollar_leftovers(self):
        from common.prompts import placeholders
        from context.turn_context import TurnContext
        from stages.decision_loop import DecisionLoopStage, _default_system_prompt
        from stages.ops_loop import OpsLoopStage, build_ops_loop_system_prompt
        main = _default_system_prompt(("knowledge_search", "find_models", "service_point"))
        self.assertIn("- knowledge_search：", main)
        self.assertEqual(placeholders(main), set())
        self.assertNotIn("rule_fallback", main)
        self.assertIn("reason.domain", main)
        self.assertIn("MainDecision", main)
        tool = get_service_tool("knowledge_search")
        ops = build_ops_loop_system_prompt("knowledge_search", tool.render(), 3)
        self.assertIn("### 服务名称", ops)
        self.assertIn("最多 3 轮模型输出", ops)
        self.assertEqual(placeholders(ops), set())

        ctx = TurnContext.from_query("prompt-test", "云顶 X2 价格")
        dl_sys, dl_user, dl_meta = DecisionLoopStage().render_stage_prompt(ctx)
        self.assertEqual(placeholders(dl_sys), set())
        self.assertEqual(placeholders(dl_user), set())
        self.assertIn("原始 query：云顶 X2 价格", dl_user)
        self.assertLess(dl_user.index("原始 query：云顶 X2 价格"),
                        dl_user.index("## 历史会话"))
        self.assertIn("MainDecision", dl_sys)
        self.assertEqual(dl_meta["history_msgs"], 0)

        ol_sys, ol_user, _ = OpsLoopStage().render_stage_prompt(
            ctx, "knowledge_search", get_service_spec("knowledge_search"))
        self.assertEqual(placeholders(ol_sys), set())
        self.assertEqual(placeholders(ol_user), set())
        self.assertIn("已选工具：knowledge_search", ol_user)

        from unittest import mock
        with mock.patch("stages.decision_loop.load_prompt",
                        return_value="bad $unknown_placeholder"):
            with self.assertRaises(ValueError):
                DecisionLoopStage().render_stage_prompt(ctx)

    def test_render_with_resolvers_order_lazy_and_dollar_safety(self):
        from common.prompts import render_with_resolvers

        called = []

        def step(name, val):
            def _fn():
                called.append(name)
                return val
            return (name, _fn)

        out = render_with_resolvers(
            "demo",
            "B=$b A=$a literal=$$escaped",
            (
                step("a", "$user_literal"),
                step("b", "2"),
                step("unused", "never"),
            ),
        )
        self.assertEqual(called, ["a", "b"])
        self.assertEqual(out, "B=2 A=$user_literal literal=$escaped")


if __name__ == "__main__":
    unittest.main()
