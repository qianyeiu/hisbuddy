"""本地冒烟测试(不需要真实平台 / 不需要 LLM key):

1. HITL 录制: 模拟人工在页面里点击/输入/写提示/点完成按钮, 断言录制到 click/type 且 note 被读取。
2. 网页知识图(纯单元): 节点归并(归一化 URL)、导航边、topK 检索命中/无关拒绝、注入渲染。
3. HITL → 记忆: 人工介入的步骤与 note 落入网页节点的证据(human_steps/human_note)。
4. li/div 选项(考试/问卷 A/B): 通用启发式收集, 进入快照、可点击; 导航 li(内含 a)去重;
   选项 div 内含图标 img 时保留带文本的 div(不被空 img 顶掉)。
5. 任务结束机制: 模型直接 done 正常返回; 持续死操作时循环层注入提示并强制收尾(不空转)。

运行: ./.venv/bin/python tests/smoke_test.py
"""

import asyncio
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import BrowserAgent  # noqa: E402
from browser import Browser  # noqa: E402
from hitl import HumanInTheLoop  # noqa: E402
from memory import KnowledgeGraph  # noqa: E402
from prompts import SYSTEM_PROMPT  # noqa: E402
from tools import TOOL_SCHEMAS, ToolRunner  # noqa: E402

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


# ---------- 1. HITL 录制 ----------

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


# ---------- 2. 网页知识图(单元) ----------

def test_knowledge_graph():
    with tempfile.TemporaryDirectory(prefix="webagent_kg_") as d:
        g = KnowledgeGraph(d)
        g.upsert_node("https://mnks.jxedt.com/ckm1/yct/", title="科目一易错题",
                      purpose="驾照科目一易错题模拟考试",
                      when_use="用户需要练习科目一易错题/参加模拟考试时",
                      how_to=["进入后直接开始答题", "点选选项即作答, 自动跳下一题", "答对5题即完成"],
                      task="驾照科目一易错题考试")
        # 归一化: 同页带跟踪参数/锚点归并到同一节点
        g.upsert_node("https://mnks.jxedt.com/ckm1/yct/?utm_source=x#top",
                      title="科目一易错题", task="再次考试")
        assert len(g.nodes) == 1, f"应归并为一个节点: {g.nodes.keys()}"
        node = list(g.nodes.values())[0]
        assert node["visit_count"] == 2, node["visit_count"]
        # 导航边 + 证据(被导航的入口页也是节点, 供关联展开)
        g.upsert_node("https://www.jxedt.com/", title="驾考宝典",
                      purpose="驾考学习/报名主站", when_use="开始驾考相关操作时",
                      how_to=["从这里进入各考试/学习入口"], task="驾照科目一易错题考试")
        g.add_edge("https://www.jxedt.com/", "https://mnks.jxedt.com/ckm1/yct/")
        g.add_evidence("https://mnks.jxedt.com/ckm1/yct/?utm_source=y",
                       human_steps=[{"action": "click", "target": {"tag": "div", "text": "A. 违章行为"}}],
                       human_note="注意自动跳题")
        g.save()

        # 落盘/加载一致
        g2 = KnowledgeGraph(d).load()
        assert len(g2.nodes) == 2 and len(g2.edges) == 1, (g2.nodes, g2.edges)
        assert g2.nodes["https://mnks.jxedt.com/ckm1/yct/"]["evidence"]["human_note"] == "注意自动跳题"

        # 检索: 相关任务命中
        feats = {"intent": "考驾照科目一易错题", "keywords": ["考试", "驾照"],
                 "entities": [], "task_type": "exam", "url_hints": ["mnks.jxedt.com"]}
        top = g2.retrieve_topk(feats, "帮我考驾照科目一易错题", k=3)
        assert top and top[0][1]["url"].startswith("https://mnks.jxedt.com"), top

        # 无关任务拒绝
        top_bad = g2.retrieve_topk({}, "查询今天的天气怎么样", k=3)
        assert not top_bad, f"无关任务不应命中: {top_bad}"

        # 注入渲染
        txt = g2.render_knowledge(top)
        assert "用途" in txt and "怎么做" in txt and "关联" in txt, txt
        assert "mnks.jxedt.com" in txt and "驾照科目一易错题模拟考试" in txt, txt
    print("✔ 知识图: 节点归并 / 边 / topK 检索 / 注入渲染正确")


# ---------- 3. 空白页不入知识图 ----------

async def test_no_blank_page_recorded(browser):
    """浏览器内部页(about:blank)不应成为知识图节点。"""
    page = await browser.context.new_page()
    browser.page = page
    tools = ToolRunner(browser)
    with tempfile.TemporaryDirectory(prefix="webagent_blank_") as d:
        agent = BrowserAgent(browser, FakeLLM(script=[("done", '{"answer":"ok"}')]),
                             "fake", tools, TOOL_SCHEMAS, max_steps=5, memory_dir=d)
        # 手工初始化采集器(等价于 agent.run() 里的初始化)
        agent._graph = KnowledgeGraph(d).load()
        agent._rec = {"pages": {}, "order": [], "edges": [],
                      "current_key": None, "prev_key": None}
        await tools.observe()
        assert tools.current_url().startswith("about:"), tools.current_url()
        agent._record_page()
        assert not agent._rec["order"], f"空白页不应入图: {agent._rec['order']}"
        # 也不应成为导航起点
        assert agent._rec["prev_key"] is None
    await page.close()
    print("✔ 空白页: about:blank 不建节点、不作导航起点")


# ---------- 4. HITL → 网页知识图证据 ----------

async def test_hitl_memory_feed(browser):
    """人工介入的步骤与 note 应落入网页节点的 human_steps/human_note(理解用户行为)。"""
    url = write_fixture()
    page = await browser.context.new_page()
    browser.page = page
    await page.goto(url, wait_until="domcontentloaded")
    tools = ToolRunner(browser, hitl=HumanInTheLoop(browser, terminal_fallback=False))

    async def human():
        await asyncio.sleep(0.8)  # 等接管面板注入
        await page.locator("a.project", has_text="项目A").click()
        await page.fill("#req-title", "测试需求")
        await page.fill("#__agent_note__", "请提交")
        await page.click("#__agent_done_btn__")

    with tempfile.TemporaryDirectory(prefix="webagent_hitl_mem_") as d:
        # 脚本: 先 ask_human(人工介入), 再 done。抽取时 FakeLLM 返回非 JSON → 只存原始证据。
        fake = FakeLLM(script=[
            ("ask_human", '{"question":"请选择需求对应的项目"}'),
            ("done", '{"answer":"完成"}'),
        ])
        agent = BrowserAgent(browser, fake, "fake", tools, TOOL_SCHEMAS,
                             max_steps=10, memory_dir=d)
        t = asyncio.ensure_future(human())
        ans = await agent.run("在需求平台增加需求")
        await t
        assert ans == "完成", ans

        g = KnowledgeGraph(d).load()
        assert len(g.nodes) == 1, f"应只访问一个页面: {g.nodes.keys()}"
        node = list(g.nodes.values())[0]
        acts = [s["action"] for s in node["evidence"]["human_steps"]]
        assert "click" in acts and "type" in acts, f"human_steps={acts}"
        assert node["evidence"]["human_note"] == "请提交", node["evidence"]["human_note"]
        assert node["visit_count"] >= 1
    await page.close()
    print("✔ HITL 记忆: 人工步骤 + note 落入网页节点证据")


# ---------- 4.5 登录墙检测 + 自动接管 ----------

def test_login_wall_detector():
    """登录墙启发式: URL 命中 / 密码框+登录按钮 / 密码框+登录标题; 改密页等不误报。"""
    from tools import detect_login_wall

    # URL 命中(淘宝/JD 登录页)
    assert detect_login_wall({"url": "https://login.taobao.com/member/login.jhtml",
                              "title": "淘宝登录", "meta": []})
    assert detect_login_wall({"url": "https://passport.jd.com/new/login.aspx",
                              "title": "", "meta": []})
    # 密码框 + 登录按钮(登录弹窗出现在业务页; 按钮"登 录"去空白后命中)
    assert detect_login_wall({"url": "https://example.com/", "title": "首页",
                              "meta": [{"tag": "input", "attrs": {"type": "password"}},
                                       {"tag": "button", "text": "登 录", "attrs": {}}]})
    # 密码框 + 登录标题
    assert detect_login_wall({"url": "https://example.com/", "title": "欢迎登录",
                              "meta": [{"tag": "input", "attrs": {"type": "password"}}]})
    # 误报拒绝: 普通页 / 改密页(密码框但无登录按钮、标题不含登录词)
    assert not detect_login_wall({"url": "https://example.com/home", "title": "个人中心",
                                  "meta": [{"tag": "input", "attrs": {"type": "password"}},
                                           {"tag": "button", "text": "保存修改", "attrs": {}}]})
    assert not detect_login_wall({"url": "https://example.com/search", "title": "搜索",
                                  "meta": [{"tag": "input", "attrs": {"type": "text"}}]})
    # 顶层可见 iframe 嵌登录域(淘宝首页 mini 登录弹窗就是 iframe 嵌 login.taobao.com;
    # 快照读不到跨域 iframe 内部, 但 src 本身是强信号)
    assert detect_login_wall({"url": "https://www.taobao.com/", "title": "淘宝",
                              "meta": [], "iframes": [
                                  {"src": "https://login.taobao.com/member/login.jhtml?style=mini", "visible": True}]})
    # 隐藏 iframe(Cookie 存储/追踪)不算登录墙
    assert not detect_login_wall({"url": "https://www.taobao.com/", "title": "淘宝",
                                  "meta": [], "iframes": [
                                      {"src": "https://login.taobao.com/member/login.jhtml?style=mini", "visible": False}]})
    # 可见但非登录域的 iframe(搜索建议/推荐)不算
    assert not detect_login_wall({"url": "https://www.taobao.com/", "title": "淘宝",
                                  "meta": [], "iframes": [
                                      {"src": "https://www.taobao.com/wow/z/tbhome/kissy-search", "visible": True}]})
    assert not detect_login_wall(None)
    assert not detect_login_wall({})
    print("✔ 登录墙检测: URL/密码框/登录 iframe 启发式正确, 改密页/隐藏 iframe 不误报")


async def test_login_wall_auto_hitl(browser):
    """登录墙自动接管: 检测到登录页后不等 LLM 直接请求人工, 完成后继续。"""
    html = """<!doctype html>
<html lang="zh">
<head><meta charset="utf-8"><title>登录</title></head>
<body>
  <h1>请登录</h1>
  <input id="user" placeholder="用户名">
  <input id="pass" type="password" placeholder="密码">
  <button id="submit">登 录</button>
</body>
</html>"""
    d = tempfile.mkdtemp(prefix="webagent_login_")
    p = os.path.join(d, "login.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write(html)
    page = await browser.context.new_page()
    browser.page = page
    await page.goto(f"file://{p}", wait_until="domcontentloaded")
    tools = ToolRunner(browser, hitl=HumanInTheLoop(browser, terminal_fallback=False))

    async def human():
        for _ in range(50):
            try:
                if await page.locator("#__agent_done_btn__").count() > 0:
                    break
            except Exception:  # noqa: BLE001
                pass
            await asyncio.sleep(0.1)
        await page.fill("#__agent_note__", "已用扫码登录")
        await page.click("#__agent_done_btn__")

    # 模型脚本里只有 done、没有 ask_human: 若登录墙没被自动转人工, 该测试走不到 HITL,
    # last_human_note 会为空, 下面断言即失败。
    fake = FakeLLM(script=[("done", '{"answer":"登录后继续"}')])
    agent = BrowserAgent(browser, fake, "fake", tools, TOOL_SCHEMAS,
                         max_steps=10, memory_dir=None)
    t = asyncio.ensure_future(human())
    ans = await agent.run("登录后抓数据")
    await t
    assert ans == "登录后继续", ans
    assert tools.last_human_note == "已用扫码登录", f"人工接管未被触发: note={tools.last_human_note!r}"
    assert fake.calls == 1, f"应只有一次 LLM 调用(done), 登录墙应被自动转人工: {fake.calls}"
    await page.close()
    print("✔ 登录墙自动接管: 检测到登录页自动请求人工, 完成后继续")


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


# ---------- 5. 任务结束机制(停滞检测 + 优雅收尾) ----------

class FakeLLM:
    """脚本化 LLM: 驱动 BrowserAgent._loop 测结束机制, 不碰真实 API。

    - script: 一次性 tool_call 序列 [(name, args_json), ...], 依次弹出;
    - repeat_call: (name, args_json), 每次循环都返回(模拟模型空转);
    - 收到 tool_choice='none'(收尾总结)时返回 finalize_answer 文本。
    """

    def __init__(self, finalize_answer="(无总结)", script=None, repeat_call=None):
        import types
        self._finalize_answer = finalize_answer
        self._script = list(script or [])
        self._repeat = repeat_call
        self.calls = 0  # create 调用次数
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create))

    @staticmethod
    def _resp(tool_calls=None, content=None):
        import types
        tc = None
        if tool_calls:
            tc = [types.SimpleNamespace(
                id=f"c{i}", type="function",
                function=types.SimpleNamespace(name=n, arguments=a))
                for i, (n, a) in enumerate(tool_calls)]
        msg = types.SimpleNamespace(tool_calls=tc, content=content)

        def _dump(exclude_none=False):
            d = {}
            if content is not None:
                d["content"] = content
            if tc:
                d["tool_calls"] = [{"id": t.id, "type": "function",
                                    "function": {"name": t.function.name,
                                                 "arguments": t.function.arguments}}
                                   for t in tc]
            return d
        msg.model_dump = _dump
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    async def _create(self, **kw):
        self.calls += 1
        if kw.get("tool_choice") == "none":
            return self._resp(content=self._finalize_answer)
        if self._script:
            return self._resp(tool_calls=[self._script.pop(0)])
        if self._repeat:
            return self._resp(tool_calls=[self._repeat])
        return self._resp(content="(脚本耗尽, 无更多操作)")


async def test_loop_stall_guard(browser):
    """结束机制: 模型直接 done 正常返回; 持续死操作被提示并强制收尾, 不空转。"""
    page = await browser.context.new_page()
    browser.page = page
    tools = ToolRunner(browser)
    seed = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "测试任务"}]

    # 1) 模型直接调 done → 正常返回, 一次调用即结束
    fake_ok = FakeLLM(script=[("done", '{"answer":"完成"}')])
    agent_ok = BrowserAgent(browser, fake_ok, "fake", tools, TOOL_SCHEMAS,
                            max_steps=10, memory_dir=None)
    ans_ok, complete = await agent_ok._loop("测试任务", [dict(m) for m in seed], max_steps=10)
    assert ans_ok == "完成", ans_ok
    assert complete is True
    assert fake_ok.calls == 1, fake_ok.calls

    # 2) 持续对不存在的 index 发 click(页面无变化) → 注入提示后强制收尾, 返回总结
    fake_stall = FakeLLM(repeat_call=("click", '{"index": 999}'),
                         finalize_answer="总结: 已完成作答, 卡在找不到元素")
    agent_stall = BrowserAgent(browser, fake_stall, "fake", tools, TOOL_SCHEMAS,
                               max_steps=100, memory_dir=None)
    ans_stall, complete_stall = await agent_stall._loop("考试任务", [dict(m) for m in seed],
                                                        max_steps=100)
    assert "总结" in ans_stall, ans_stall
    assert complete_stall is False
    # 默认阈值 6/10: 约 5 次死操作即强制收尾, 调用次数远小于 max_steps
    assert fake_stall.calls < 20, f"应被强制收尾而非空转: {fake_stall.calls} 次调用"

    await page.close()
    print("✔ 结束机制: 直接 done 正常返回; 死操作被提示并强制收尾(不空转)")


async def main():
    browser = Browser(headless=True)
    await browser.start()
    print(f"浏览器启动: {browser.launched_via}")
    try:
        await test_hitl(browser)
        test_knowledge_graph()
        await test_no_blank_page_recorded(browser)
        await test_hitl_memory_feed(browser)
        test_login_wall_detector()
        await test_login_wall_auto_hitl(browser)
        await test_generic_options(browser)
        await test_loop_stall_guard(browser)
    finally:
        await browser.close()
    print("\n===== SMOKE PASS =====")


if __name__ == "__main__":
    asyncio.run(main())
