import unittest

from service import load_service_prompts, service_prompt_block
from service.find_models import (
    FIND_MODELS_ARGS_SCHEMA,
    FIND_MODELS_ORDERS,
    FIND_MODELS_PARAM_OPS,
    FIND_MODELS_SCOPES,
    FIND_MODELS_TAG_LABELS,
    TOOL,
    load_prompt,
)


class ServiceFindModelsTests(unittest.TestCase):
    def test_schema_contract(self):
        self.assertEqual(FIND_MODELS_ARGS_SCHEMA["minProperties"], 1)
        props = FIND_MODELS_ARGS_SCHEMA["properties"]
        for key in ("budget_min", "budget_max", "publish_start", "publish_end",
                    "publish_range", "model", "series", "params", "scope",
                    "tags", "sort_by", "order", "limit", "exclude_previous"):
            self.assertIn(key, props)
        self.assertEqual(FIND_MODELS_ORDERS, ("asc", "desc", "random"))
        self.assertEqual(props["scope"]["items"]["enum"], list(FIND_MODELS_SCOPES))
        self.assertEqual(props["tags"]["items"]["enum"],
                         list(FIND_MODELS_TAG_LABELS.keys()))
        self.assertEqual(props["params"]["items"]["properties"]["op"]["enum"],
                         list(FIND_MODELS_PARAM_OPS))
        self.assertEqual(props["order"]["enum"], list(FIND_MODELS_ORDERS))

    def test_service_prompt_loaded_and_composed(self):
        self.assertEqual(TOOL.validate(), [])
        prompt = load_prompt()
        self.assertEqual(prompt, TOOL.render())
        for heading in ("服务名称", "使用说明", "入参", "入参说明",
                        "预期返回形式", "返回参数解释"):
            self.assertIn("### " + heading, prompt)
        self.assertIn("find_models", prompt)
        self.assertIn("budget_max", prompt)
        self.assertIn("scope", prompt)
        self.assertIn("exclude_previous", prompt)
        for series_name in ("净白 S", "净界 P", "天工 T", "云顶 X"):
            self.assertIn(series_name, prompt)
        self.assertIn("order 为 asc/desc 时必须与 limit 同时出现或同时省略", prompt)
        prompts = load_service_prompts()
        self.assertIn("find_models", prompts)
        block = service_prompt_block()
        self.assertIn(prompt, block)

    def test_manifest_supports_direct_reply_flags(self):
        from service import SERVICE_MANIFEST, get_service_spec

        self.assertTrue(SERVICE_MANIFEST["service_point"].supports_direct_reply)
        self.assertTrue(SERVICE_MANIFEST["find_models"].supports_direct_reply)
        self.assertFalse(SERVICE_MANIFEST["knowledge_search"].supports_direct_reply)
        self.assertTrue(get_service_spec("service_point")["supports_direct_reply"])
        self.assertFalse(get_service_spec("knowledge_search")["supports_direct_reply"])


if __name__ == "__main__":
    unittest.main()
