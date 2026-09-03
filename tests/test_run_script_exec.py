"""run_script 执行器 `ToolRunner._do_run_script` 的离线集成测试(假 Page, 无浏览器/无 LLM)。

用鸭子类型的 FakePage 模拟 ego_lite 页面 evaluate/goto/keyboard, 验证:
- 一批动作按序执行(goto → click → type → press → sleep), 元素按 loc 语义定位;
- 中途中止时返回"第几步失败", last_script_ops 只含已成功步骤;
- 目标缺失时报"找不到目标"(不打崩, 交回给 LLM 补救);
- steps 过长被拒绝。

运行: ./.venv/bin/python tests/test_run_script_exec.py
"""

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tools  # noqa: E402
from tools import ToolRunner  # noqa: E402

# 打快测试: 关掉批内 settle 与"找不到就下滚找"的等待
tools.RUN_SCRIPT_STEP_SLEEP = 0
tools._LOCATE_RETRY_S = 0
tools._LOCATE_MAX_SCREENS = 0

META = [
    {"tag": "button", "text": "提交需求", "attrs": {}, "loc": "#submit"},
    {"tag": "input", "text": "", "attrs": {"type": "text", "placeholder": "需求标题", "name": "title"}, "loc": "#title"},
    {"tag": "button", "text": "加入购物车", "attrs": {}, "loc": "#cart1"},
    {"tag": "button", "text": "加入购物车", "attrs": {}, "loc": "#cart2"},
]


class FakeKeyboard:
    def __init__(self, page):
        self.page = page

    async def press(self, key):
        self.page.key_pressed = key
        self.page.calls.append(("press", key))


class FakePage:
    def __init__(self, url="https://example.com/start"):
        self.url = url
        self.calls = []
        self.key_pressed = None
        self.keyboard = FakeKeyboard(self)
        self.meta = META

    async def evaluate(self, expr, arg=None):
        if "r.url" in expr:  # 快照采集表达式
            return {"url": self.url, "title": "T", "text": "body", "meta": self.meta, "iframes": []}
        if "window.scrollTo" in expr or "window.scrollBy" in expr:
            self.calls.append(("scroll", None))
            return True
        # EGO 动作: 末尾 `( ... )({...json...})`, rsplit 取出动作参数对象
        try:
            argjs = expr.rsplit(")(", 1)[1].rstrip(")")
            parsed = json.loads(argjs)
        except Exception:  # noqa: BLE001
            parsed = None
        self.calls.append(("action", parsed))
        return True

    async def goto(self, url, wait_until=None, timeout=None):
        self.url = url
        self.calls.append(("goto", url))
        return None


class FakeBrowser:
    backend = "ego_lite"

    def __init__(self):
        self.page = FakePage()


def _mk():
    b = FakeBrowser()
    return ToolRunner(b, hitl=None), b


def test_ordered_flow():
    tr, b = _mk()
    out = asyncio.run(tr._do_run_script([
        {"op": "goto", "url": "https://example.com/form"},
        {"op": "click", "target": "提交需求"},
        {"op": "type", "target": {"placeholder": "需求标题"}, "text": "加个导出功能"},
        {"op": "press", "key": "Enter"},
        {"op": "sleep", "ms": 200},
    ]))
    kinds = [c[0] for c in b.page.calls]
    assert kinds == ["goto", "action", "action", "press"], kinds
    # 语义定位: click 应命中 #submit, type 应命中 #title, 与快照顺序无关
    locs = [c[1].get("loc") for c in b.page.calls if c[0] == "action"]
    assert locs == ["#submit", "#title"], locs
    assert b.page.url == "https://example.com/form"
    assert b.page.key_pressed == "Enter"
    assert out.startswith("已连续执行 5 步"), out
    ops = [o["op"] for o in tr.last_script_ops]
    assert ops == ["goto", "click", "type", "press", "sleep"], ops


def test_goto_updates_url_before_next_relocate():
    tr, b = _mk()
    asyncio.run(tr._do_run_script([
        {"op": "goto", "url": "https://example.com/b"},
        {"op": "click", "target": "加入购物车", "which": 2},
    ]))
    # which=2 → 第二个"加入购物车"
    loc = [c[1].get("loc") for c in b.page.calls if c[0] == "action"][0]
    assert loc == "#cart2", loc


def test_missing_target_reports_step():
    tr, _ = _mk()
    out = asyncio.run(tr._do_run_script([{"op": "click", "target": "不存在的按钮"}]))
    assert "第 1 步 click 失败" in out, out
    assert "找不到目标" in out, out
    assert tr.last_script_ops == [], tr.last_script_ops  # 失败步不录


def test_steps_too_long_rejected():
    tr, _ = _mk()
    out = asyncio.run(tr.run("run_script", {"steps": [{"op": "sleep", "ms": 1}] * 20}))
    assert "执行失败" in out and "最多" in out, out


def test_unknown_op_stops_batch():
    tr, b = _mk()
    out = asyncio.run(tr._do_run_script([
        {"op": "click", "target": "提交需求"},
        {"op": "hover", "target": "x"},
    ]))
    assert "第 2 步 hover 失败" in out, out
    assert "未知 op" in out, out
    assert [o["op"] for o in tr.last_script_ops] == ["click"], out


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
