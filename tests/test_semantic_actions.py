"""run_script 语义定位 `_match_target` 的纯单元测试(无浏览器 / 无 LLM)。

覆盖: 可见文本唯一命中、短文本优于长卡片文本、placeholder/aria-label/name/type 属性命中、
dict 多键"全部命中才选"、which 指定第几个、无命中返回 None。

运行: ./.venv/bin/python tests/test_semantic_actions.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import _match_target  # noqa: E402


def E(tag, text="", attrs=None, loc=None):
    return {"tag": tag, "text": text, "attrs": attrs or {}, "loc": loc or f"#{text}"}


def test_unique_visible_text():
    meta = [E("a", "项目A", {}, "#projA"), E("button", "提交需求", {}, "#submit")]
    assert _match_target(meta, "提交需求")["loc"] == "#submit"
    assert _match_target(meta, "项目A")["loc"] == "#projA"


def test_short_specific_beats_long_card():
    # 卡片文本很长且内含"加入购物车", 单独按钮文本即"加入购物车" → 应选中按钮(更具体)
    meta = [
        E("a", "无线降噪耳机 主动降噪 20小时续航 购买人数1万+ 加入购物车查看详情", {}, "#card1"),
        E("a", "白色耳机 普通版 已加入购物车", {}, "#card2"),
        E("button", "加入购物车", {}, "#btn"),
    ]
    assert _match_target(meta, "加入购物车")["loc"] == "#btn"


def test_text_substring_of_option():
    meta = [E("li", "A. 北京", {}, "#opt1"), E("li", "B. 上海", {}, "#opt2")]
    assert _match_target(meta, "北京")["loc"] == "#opt1"


def test_placeholder_attr():
    meta = [
        E("input", "", {"type": "text", "placeholder": "请输入手机号", "name": "phone"}, "#phone"),
        E("input", "", {"type": "password", "placeholder": "密码", "name": "pw"}, "#pw"),
    ]
    assert _match_target(meta, {"placeholder": "手机号"})["loc"] == "#phone"
    assert _match_target(meta, {"placeholder": "密码"})["loc"] == "#pw"


def test_dict_all_keys_required():
    meta = [
        E("input", "", {"type": "text", "placeholder": "搜索", "name": "q"}, "#q1"),
        E("input", "", {"type": "text", "placeholder": "搜索", "name": "other"}, "#q2"),
    ]
    assert _match_target(meta, {"placeholder": "搜索", "name": "q"})["loc"] == "#q1"


def test_type_attr():
    meta = [
        E("input", "", {"type": "text", "placeholder": "账号"}, "#u"),
        E("input", "", {"type": "password", "placeholder": "密码"}, "#pw"),
    ]
    assert _match_target(meta, {"type": "password"})["loc"] == "#pw"


def test_aria_label_fallback_when_no_text():
    meta = [E("div", "", {"aria-label": "关闭弹窗"}, "#close")]
    assert _match_target(meta, "关闭弹窗")["loc"] == "#close"


def test_which_second_occurrence():
    meta = [
        E("button", "加入购物车", {}, "#cart1"),
        E("button", "加入购物车", {}, "#cart2"),
        E("button", "加入购物车", {}, "#cart3"),
    ]
    assert _match_target(meta, "加入购物车", which=1)["loc"] == "#cart1"
    assert _match_target(meta, "加入购物车", which=2)["loc"] == "#cart2"
    # 越界 → 视为找不到(宁可不点也不要点错第 N 个)
    assert _match_target(meta, "加入购物车", which=9) is None


def test_no_match():
    meta = [E("button", "登录", {}, "#login")]
    assert _match_target(meta, "注册") is None
    assert _match_target(meta, "") is None
    assert _match_target([], "登录") is None


def _run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for t in tests:
        try:
            t()
            print(f"✓ {t.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"✗ {t.__name__}: {e}")
    print(f"\n{len(tests) - fails}/{len(tests)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(_run())
