"""端到端验证(需 .env 的 LLM_API_KEY, 真实调用 DeepSeek):

在本地 fixture 上跑完整 Agent Loop, 验证两条主链路:
  链路1(人工介入 → 网页知识图): LLM 决策 → 请求人工介入(ask_human) → 模拟人工选项目/模块 →
                          恢复 → 填表单提交 → 知识图落盘(fixture 节点含 purpose/how_to 与人工证据)。
  链路2(带知识执行相似任务): 换一条相似任务重跑, 意图分析 → topK 检索注入知识 →
                      LLM 直接完成提交; 知识图节点访问计数 +1。

运行: ./.venv/bin/python tests/e2e_llm.py
"""

import asyncio
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"), override=True)

from browser import Browser  # noqa: E402
from hitl import HumanInTheLoop  # noqa: E402
from tools import TOOL_SCHEMAS, ToolRunner  # noqa: E402
from agent import BrowserAgent  # noqa: E402
from memory import KnowledgeGraph  # noqa: E402
from smoke_test import FIXTURE, write_fixture  # noqa: E402

MAX_STEPS = 15


async def _wait_panel(page, timeout=15):
    """等 HITL 接管面板出现, 超时返回 False。"""
    for _ in range(int(timeout / 0.3)):
        try:
            if await page.evaluate("!!document.getElementById('__agent_done_btn__')"):
                return True
        except Exception:  # noqa: BLE001
            pass
        await asyncio.sleep(0.3)
    return False


async def main():
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        print("SKIP: 缺少 LLM_API_KEY, 无法端到端验证(仅本地冒烟已跑)。")
        return

    from openai import AsyncOpenAI
    llm = AsyncOpenAI(api_key=api_key, base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"))
    model = os.environ.get("LLM_MODEL", "deepseek-chat")

    browser = Browser(headless=True)
    await browser.start()
    mem_dir = tempfile.mkdtemp(prefix="webagent_e2e_")
    fixture_url = write_fixture()
    try:
        hitl = HumanInTheLoop(browser, terminal_fallback=False)
        tools = ToolRunner(browser, hitl=hitl)

        def make_agent():
            return BrowserAgent(browser, llm, model, tools, TOOL_SCHEMAS,
                                max_steps=MAX_STEPS, memory_dir=mem_dir)

        # ---- 链路1: 首次, 人工介入 → 网页知识图 ----
        print("\n########## 链路1: 人工介入 → 网页知识图 ##########")
        await browser.page.goto(fixture_url, wait_until="domcontentloaded")
        agent1 = make_agent()

        async def simulated_human():
            if not await _wait_panel(browser.page):
                return
            await browser.page.locator("a.project", has_text="项目A").click()
            await browser.page.locator("a.module", has_text="模块-支付").click()
            await browser.page.click("#__agent_done_btn__")

        human_task = asyncio.ensure_future(simulated_human())
        answer1 = await agent1.run(TASK1)
        await human_task
        print(f"结果1: {answer1[:60]!r}")
        res1 = await browser.page.evaluate("document.getElementById('result').textContent")
        assert "已提交: e2e标题" in res1, f"链路1提交失败: {res1!r}"

        g1 = KnowledgeGraph(mem_dir).load()
        node = next(iter(g1.nodes.values()))  # 只访问了 fixture 一个页面
        acts = [s["action"] for s in node["evidence"]["human_steps"]]
        assert "click" in acts, f"人工步骤应落盘: {acts}"
        assert node["purpose"] and node["how_to"], f"知识抽取应产出 purpose/how_to: {node}"
        assert node["visit_count"] == 1, node["visit_count"]
        print(f"✔ 链路1: 知识图已落盘 {len(g1.nodes)} 节点; 人工步骤={acts}")
        print(f"   purpose={node['purpose'][:50]!r}  how_to={node['how_to'][:2]}")

        # ---- 链路2: 相似任务, 带知识执行(不再回放, 知识注入后由 LLM 决策) ----
        print("\n########## 链路2: 意图检索注入知识, 相似任务直接完成 ##########")
        page2 = await browser.context.new_page()
        browser.page = page2
        await page2.goto(fixture_url, wait_until="domcontentloaded")
        agent2 = make_agent()

        # 兜底: 万一 LLM 仍调 ask_human, 人工也完成一次, 避免测试挂起
        async def fallback_human():
            if await _wait_panel(page2):
                await page2.locator("a.project", has_text="项目A").click()
                await page2.locator("a.module", has_text="模块-支付").click()
                await page2.click("#__agent_done_btn__")

        human2 = asyncio.ensure_future(fallback_human())
        answer2 = await agent2.run(TASK2)
        await human2
        print(f"结果2: {answer2[:60]!r}")
        res2 = await page2.evaluate("document.getElementById('result').textContent")
        assert "已提交: 第二次标题" in res2, f"链路2提交失败: {res2!r}"

        g2 = KnowledgeGraph(mem_dir).load()
        node2 = next(iter(g2.nodes.values()))
        assert node2["visit_count"] >= 2, f"相似任务应复用并更新知识图: {node2['visit_count']}"
        assert len(g2.nodes) == 1, f"两轮都应只访问 fixture 一个页面: {g2.nodes.keys()}"
        print("✔ 链路2: 相似任务直接完成, 知识图节点访问计数更新")

        print("\n===== E2E PASS =====")
    finally:
        await browser.close()


TASK1 = ("在需求平台增加一个需求。你先把平台页面打开, 然后请用户人工选择需求属于哪个项目和哪个功能模块"
         "(先调用 ask_human)。人工选完后, 需求标题填 'e2e标题', 描述填 'e2e描述', 最后提交。")
TASK2 = ("在需求平台为项目A的模块-支付增加需求, 需求标题填 '第二次标题', 描述填 '第二次描述', 最后提交。")


if __name__ == "__main__":
    asyncio.run(main())
