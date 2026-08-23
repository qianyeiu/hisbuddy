"""本地冒烟测试(不需要真实平台 / 不需要 LLM key):

1. 回放: 语义 trace 确定性执行导航+选择, 在第一个 type 处暂停; 剩余 type+提交链路可用工具直接跑通。
2. HITL 录制: 模拟人工在页面里点击/输入/写提示/点完成按钮, 断言录制到 click/type 且 note 被读取。
3. 记忆匹配: MemoryStore.save 后, 相似措辞的新任务能 find_best_match 命中。
4. match_target 单元断言。
5. li/div 选项(考试/问卷 A/B): 通用启发式收集, 进入快照、可点击; 导航 li(内含 a)去重; 选项 div 内含图标 img 时保留带文本的 div(不被空 img 顶掉)。

运行: ./.venv/bin/python tests/smoke_test.py
"""

import asyncio
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from browser import Browser  # noqa: E402
from hitl import HumanInTheLoop  # noqa: E402
from memory import MemoryStore  # noqa: E402
from replay import ReplayEngine, match_target  # noqa: E402
from tools import ToolRunner  # noqa: E402

FIXTURE = """<!doctype html>
<html lang="zh">
<head><meta charset="utf-8"><title>需求平台</title></head>
<body>
  <h1>需求平台</h1>
  <div id="projects">
    <a href="#" class="project">项目A</a>
    <a href="#" class="project">项目B</a>
  </div>
  <div id="modules"></div>
  <form id="form" style="display:none">
    <input id="req-title" placeholder="需求标题">
    <textarea id="req-desc" placeholder="需求描述"></textarea>
    <select id="module">
      <option>模块-支付</option>
      <option>模块-订单</option>
    </select>
    <button id="submit" type="button">提交需求</button>
  </form>
  <div id="result"></div>
  <script>
    document.querySelectorAll('.project').forEach(a => {
      a.addEventListener('click', (e) => {
        e.preventDefault();
        document.getElementById('modules').innerHTML =
          ['模块-支付', '模块-订单'].map(m =>
            '<a href="#module=' + m + '" class="module">' + m + '</a>').join('');
        document.getElementById('form').style.display = 'block';
      });
    });
    document.addEventListener('click', (e) => {
      if (e.target.classList && e.target.classList.contains('module')) {
        e.preventDefault();
        document.getElementById('module').value = e.target.textContent.trim();
      }
    });
    document.getElementById('submit').addEventListener('click', () => {
      document.getElementById('result').textContent =
        '已提交: ' + document.getElementById('req-title').value;
    });
  </script>
</body>
</html>"""


def write_fixture():
    d = tempfile.mkdtemp(prefix="webagent_smoke_")
    p = os.path.join(d, "platform.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write(FIXTURE)
    return f"file://{p}"


# ---------- 1. 回放 ----------

async def test_replay(browser):
    url = write_fixture()
    page = await browser.context.new_page()
    browser.page = page
    tools = ToolRunner(browser)

    trace = [
        {"action": "goto", "url": url},
        {"action": "click", "target": {"tag": "a", "attrs": {"href": "#"}, "text": "项目A"}},
        {"action": "click", "target": {"tag": "a", "attrs": {"href": "#"}, "text": "模块-支付"}},
        {"action": "type", "target": {"tag": "input", "attrs": {"placeholder": "需求标题"}, "text": ""},
         "value": "增加支付回调"},
        {"action": "click", "target": {"tag": "button", "attrs": {}, "text": "提交需求"}},
    ]
    engine = ReplayEngine(browser, tools)
    result = await engine.try_replay(trace)
    assert result.ok and result.pause_at_type and result.done == 3, result

    # 导航/选择已自动执行: 表单可见, 下拉选中模块-支付
    select_val = await page.evaluate("document.getElementById('module').value")
    assert select_val == "模块-支付", f"select={select_val}"
    form_visible = await page.evaluate("document.getElementById('form').style.display")
    assert form_visible == "block", f"form={form_visible}"

    # 剩余 type+submit 链路(LLM 接手后的等价操作)验证
    await tools.observe()
    meta = tools.current_meta()
    idx_title = match_target(meta, {"tag": "input", "attrs": {"placeholder": "需求标题"}, "text": ""})
    assert idx_title is not None, "找不到标题输入框"
    await tools.run("type_text", {"index": idx_title, "text": "增加支付回调"})
    idx_submit = match_target(meta, {"tag": "button", "attrs": {}, "text": "提交需求"})
    assert idx_submit is not None, "找不到提交按钮"
    await tools.run("click", {"index": idx_submit})
    res = await page.evaluate("document.getElementById('result').textContent")
    assert "已提交: 增加支付回调" in res, f"result={res}"

    await page.close()
    print("✔ 回放: 导航+选择自动执行, type 暂停, 剩余链路跑通")


# ---------- 2. HITL 录制 ----------

async def test_hitl(browser):
    url = write_fixture()
    page = await browser.context.new_page()
    browser.page = page
    await page.goto(url, wait_until="domcontentloaded")

    hitl = HumanInTheLoop(browser, terminal_fallback=False)

    async def human():
        await asyncio.sleep(0.8)  # 等面板注入
        await page.locator("a.project", has_text="项目B").click()
        await page.fill("#req-title", "测试需求")
        await page.fill("#__agent_note__", "请提交")
        await page.click("#__agent_done_btn__")

    task = asyncio.ensure_future(hitl.run("请选择需求对应的项目"))
    await asyncio.sleep(0.6)
    await human()
    steps, note = await task

    actions = [s["action"] for s in steps]
    assert "click" in actions, f"steps={steps}"
    assert "type" in actions, f"steps={steps}"
    type_step = next(s for s in steps if s["action"] == "type")
    assert type_step.get("value") == "测试需求", type_step
    assert note == "请提交", f"note={note!r}"

    await page.close()
    print("✔ HITL: 人工点击/输入被录制, 提示 note 被读取")


# ---------- 3. 记忆匹配 ----------

def test_memory():
    with tempfile.TemporaryDirectory(prefix="webagent_mem_") as d:
        store = MemoryStore(d)
        store.save("在需求平台为项目A的模块-支付增加需求",
                   [{"action": "goto", "url": "https://x"}], complete=True)
        m = store.find_best_match("帮我在需求平台为项目A增加需求")
        assert m is not None, "相似任务应命中记忆"
        assert m["score"] >= 0.5, m["score"]
        assert m["complete"] is True
        # 完全无关任务不应命中
        m2 = store.find_best_match("查询今天的天气")
        assert m2 is None, "无关任务不应命中"
    print("✔ 记忆匹配: 相似命中 / 无关拒绝")


# ---------- 4. li / div 选项(考试/问卷 A/B) ----------

async def test_generic_options(browser):
    """回归: <li> 与 cursor:pointer 的 <div> 选项都进入快照并可点击; 导航 li(内含 a)去重。"""
    html = """<!doctype html>
<html lang="zh">
<head><meta charset="utf-8"><title>模拟考试</title></head>
<body>
  <h1>科目一</h1>
  <ul id="opts">
    <li id="oA" class="opt">A. 红灯亮时</li>
    <li id="oB" class="opt">B. 绿灯亮时</li>
  </ul>
  <div id="divopts">
    <div id="dA" class="dopt" style="cursor:pointer">A. 起步前检查</div>
    <div id="dB" class="dopt" style="cursor:pointer">B. 直接起步</div>
  </div>
  <div id="divopts2">
    <div id="eA" class="eopt" style="cursor:pointer"><img src="circle.png" width="16" height="16" style="cursor:pointer">A. 带图标选项</div>
    <div id="eB" class="eopt" style="cursor:pointer"><img src="circle.png" width="16" height="16" style="cursor:pointer">B. 带图标选项2</div>
  </div>
  <nav><ul id="nav"><li><a href="#">首页</a></li></ul></nav>
  <div id="picked"></div>
  <script>
    document.querySelectorAll('#opts li, #divopts .dopt, #divopts2 .eopt').forEach(el => {
      el.addEventListener('click', () => {
        document.getElementById('picked').textContent = 'pick:' + el.id;
      });
    });
  </script>
</body>
</html>"""
    d = tempfile.mkdtemp(prefix="webagent_opts_")
    p = os.path.join(d, "opts.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write(html)
    page = await browser.context.new_page()
    browser.page = page
    await page.goto(f"file://{p}", wait_until="domcontentloaded")
    tools = ToolRunner(browser)
    await tools.observe()
    meta = tools.current_meta()

    li_meta = [m for m in meta if m["tag"] == "li"]
    assert any("红灯亮时" in m["text"] for m in li_meta), f"应收集到选项 li: {li_meta}"
    assert not any("首页" in m["text"] for m in li_meta), f"导航 li(内含 a)不应刷屏: {li_meta}"

    div_meta = [m for m in meta if m["tag"] == "div"]
    assert any("起步前检查" in m["text"] for m in div_meta), f"应收集到 cursor:pointer 的 div 选项: {div_meta}"

    # 点击 li 选项
    idx_li = next(i for i, m in enumerate(meta) if m["tag"] == "li" and "红灯亮时" in m["text"])
    await tools.run("click", {"index": idx_li})
    assert await page.evaluate("document.getElementById('picked').textContent") == "pick:oA"
    # 点击 div 选项
    idx_div = next(i for i, m in enumerate(meta) if m["tag"] == "div" and "起步前检查" in m["text"])
    await tools.run("click", {"index": idx_div})
    assert await page.evaluate("document.getElementById('picked').textContent") == "pick:dA"

    # 选项 div 内含 cursor:pointer 的图标 img: 应保留带文本的 div, 不能被空 <img> 顶掉
    eopt_meta = [m for m in meta if m["tag"] == "div" and "带图标选项" in m["text"]]
    assert any("带图标选项" in m["text"] for m in eopt_meta), f"选项 div(内含 img)应收集到: {eopt_meta}"
    assert not any(m["tag"] == "img" for m in meta), f"装饰性 img 不应单独进快照: {[m for m in meta if m['tag'] == 'img']}"
    idx_e = next(i for i, m in enumerate(meta) if m["tag"] == "div" and "带图标选项" in m["text"])
    await tools.run("click", {"index": idx_e})
    assert await page.evaluate("document.getElementById('picked').textContent") == "pick:eA"

    await page.close()
    print("✔ li/div 选项: 均进入快照并可点击; 导航 li(含 a)被去重")


# ---------- 5. match_target 单元 ----------

def test_match_target_unit():
    meta = [
        {"tag": "a", "attrs": {"href": "#"}, "text": "项目A"},
        {"tag": "a", "attrs": {"href": "#"}, "text": "项目B"},
        {"tag": "input", "attrs": {"placeholder": "需求标题", "id": "req-title"}, "text": ""},
    ]
    assert match_target(meta, {"tag": "a", "attrs": {}, "text": "项目A"}) == 0
    assert match_target(meta, {"tag": "input", "attrs": {"placeholder": "需求标题"}, "text": ""}) == 2
    assert match_target(meta, {"tag": "a", "attrs": {}, "text": "不存在的项目"}) is None
    print("✔ match_target: 文本/属性匹配与拒绝正确")


async def main():
    browser = Browser(headless=True)
    await browser.start()
    print(f"浏览器启动: {browser.launched_via}")
    try:
        await test_replay(browser)
        await test_hitl(browser)
        test_memory()
        test_match_target_unit()
        await test_generic_options(browser)
    finally:
        await browser.close()
    print("\n===== SMOKE PASS =====")


if __name__ == "__main__":
    asyncio.run(main())
