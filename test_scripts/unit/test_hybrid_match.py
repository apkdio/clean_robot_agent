"""公共词表判别的契约：精确优先、shadow 不改行为、on 才采用混合结果。"""
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(_SCRIPT_DIR)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.dirname(_SCRIPT_DIR)))

from test_scripts._runner import *
from service import hybrid_match as hm


def test_exact_hit_skips_index():
    old_index = hm._index
    hm._index = lambda stage, words: (_ for _ in ()).throw(AssertionError("不应构建索引"))
    try:
        _assert_true(hm.match("机器人故障了", ["故障"], stage="unit:exact"), "精确命中")
        _assert_eq(hm.score("机器人故障了", ["故障"], stage="unit:exact").score, 1.0,
                   "精确命中直接给满分")
    finally:
        hm._index = old_index


def test_empty_words_and_unavailable_index_fall_back():
    old_index = hm._index
    hm._index = lambda stage, words: None
    try:
        _assert_false(hm.match("机器人不动了", [], stage="unit:empty"), "空词表不命中")
        _assert_false(hm.match("机器人不动了", ["故障"], stage="unit:degraded"),
                      "混合不可用时退回精确匹配")
        result = hm.score("机器人不动了", ["故障"], stage="unit:degraded")
        _assert_true(result.degraded, "索引不可用标记 degraded")
        _assert_false(result.hit, "降级时不产生语义命中")
    finally:
        hm._index = old_index


def test_shadow_never_changes_exact_result():
    old_mode, old_score = hm._mode, hm.score
    hm._mode = lambda stage: "shadow"
    hm.score = lambda query, words, stage: hm.MatchResult(
        True, 0.9, False, "故障", 0.9, 0.1, False)
    try:
        _assert_false(hm.match("机器人不动了", ["故障"], stage="unit:shadow"),
                      "shadow 只记录，不改变原判断")
    finally:
        hm._mode, hm.score = old_mode, old_score


def test_on_uses_semantic_hit():
    old_mode, old_score = hm._mode, hm.score
    hm._mode = lambda stage: "on"
    hm.score = lambda query, words, stage: hm.MatchResult(
        True, 0.9, False, "故障", 0.9, 0.1, False)
    try:
        _assert_true(hm.match("机器人不动了", ["故障"], stage="unit:on"),
                     "on 采用混合命中")
    finally:
        hm._mode, hm.score = old_mode, old_score


def test_exact_path_is_still_a_subset_of_words():
    _assert_true(hm._exact("机器人坏了", ["坏了", "故障"])[0], "任一精确短语命中")
    _assert_eq(hm._exact("机器人坏了", ["坏了", "故障"])[1], "坏了", "返回命中的短语")
    _assert_false(hm._exact("今天天气怎么样", ["坏了", "故障"])[0], "不相关句子不命中")


def test_score_words_keeps_exact_length_score():
    _assert_eq(hm.score_words("机器人坏了", ["坏了", "故障"], stage="unit:words"), 2.0,
               "精确命中沿用词长分")
    old_index = hm._index
    hm._index = lambda stage, words: None
    try:
        _assert_eq(hm.score_words("机器人不动了", ["故障"], stage="unit:words"), 0.0,
                   "混合不可用时排序 stage 退回精确分")
    finally:
        hm._index = old_index


TESTS = [test_exact_hit_skips_index,
         test_empty_words_and_unavailable_index_fall_back,
         test_shadow_never_changes_exact_result,
         test_on_uses_semantic_hit,
         test_exact_path_is_still_a_subset_of_words,
         test_score_words_keeps_exact_length_score]


def run():
    reset()
    return run_tests("公共词表判别测试", TESTS)


if __name__ == "__main__":
    passed, total, skipped = run()
    sys.exit(0 if passed == total else 1)
