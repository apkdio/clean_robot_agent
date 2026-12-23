import unittest

from common.prompts import load_prompt_file
from service import load_service_prompts, service_prompt_block
from service.find_models import (
    FIND_MODELS_ARGS_SCHEMA,
    FIND_MODELS_ORDERS,
    FIND_MODELS_PARAM_OPS,
    FIND_MODELS_SCOPES,
    FIND_MODELS_TAG_LABELS,
    PROMPT_PATH,
    load_prompt,
)


class ServiceFindModelsTests(unittest.TestCase):
    def test_schema_contract(self):
        self.assertEqual(FIND_MODELS_ARGS_SCHEMA["minProperties"], 1)
        props = FIND_MODELS_ARGS_SCHEMA["properties"]
        for key in ("budget_min", "budget_max", "publish_start", "publish_end",
                    "publish_range", "model", "series", "params", "scope",
                    "tags", "sort_by", "order", "limit"):
            self.assertIn(key, props)
        self.assertEqual(props["scope"]["items"]["enum"], list(FIND_MODELS_SCOPES))
        self.assertEqual(props["tags"]["items"]["enum"],
                         list(FIND_MODELS_TAG_LABELS.keys()))
        self.assertEqual(props["params"]["items"]["properties"]["op"]["enum"],
                         list(FIND_MODELS_PARAM_OPS))
        self.assertEqual(props["order"]["enum"], list(FIND_MODELS_ORDERS))

    def test_service_prompt_loaded_and_composed(self):
        prompt = load_prompt()
        self.assertEqual(prompt, load_prompt_file(PROMPT_PATH))
        self.assertIn("find_models 服务", prompt)
        self.assertIn("budget_max", prompt)
        self.assertIn("scope", prompt)
        self.assertIn("必须同时出现", prompt)
        prompts = load_service_prompts()
        self.assertIn("find_models", prompts)
        block = service_prompt_block()
        self.assertIn(prompt, block)


if __name__ == "__main__":
    unittest.main()
