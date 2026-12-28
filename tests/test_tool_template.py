import unittest

from common.prompts import placeholders, render_text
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
from service.tool_template import ToolField, ToolTemplate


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
        from validation import get_validator

        bootstrap_services()
        names = {"knowledge_search", "find_models", "service_point"}
        self.assertEqual(set(SERVICE_MANIFEST), names)
        for name, entry in SERVICE_MANIFEST.items():
            self.assertIs(get_executor(name), entry.executor)
            self.assertIs(get_validator(name), entry.validator)
            spec = get_service_spec(name)
            self.assertIs(spec["executor"], entry.executor)
            self.assertIs(spec["validator"], entry.validator)
        validate_service_registry(["knowledge_search", "find_models", "service_point"])
        with self.assertRaises(ToolContractError):
            validate_service_registry(["knowledge_search"])
        with self.assertRaises(ToolContractError):
            validate_service_registry([
                "knowledge_search", "find_models", "service_point", "extra",
            ])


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
        from stages.decision_loop import _default_system_prompt
        from stages.ops_loop import build_ops_loop_system_prompt
        main = _default_system_prompt(("knowledge_search", "find_models", "service_point"))
        self.assertIn("- knowledge_search：", main)
        self.assertNotIn("$tool_menu", main)
        self.assertNotIn("$reason_enums", main)
        self.assertNotIn("rule_fallback", main)
        self.assertIn("reason.domain", main)
        self.assertIn("MainDecision", main)
        tool = get_service_tool("knowledge_search")
        ops = build_ops_loop_system_prompt("knowledge_search", tool.render(), 3)
        self.assertIn("### 服务名称", ops)
        self.assertIn("最多 3 轮模型输出", ops)
        self.assertNotIn("$tool_skill", ops)
        self.assertNotIn("$max_turns", ops)


if __name__ == "__main__":
    unittest.main()
