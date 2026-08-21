"""端到端验证(需 .env 的 LLM_API_KEY, 真实调用 DeepSeek):

在本地 fixture 上跑完整 Agent Loop, 验证两条主链路:
  链路1(人工介入 + 记忆): LLM 决策 → 请求人工介入(ask_human) → 模拟人工选项目/模块 →
                          恢复 → 填表单提交 → 记忆落盘。
  链路2(记忆回放): 换一条相似任务重跑, 应自动回放人工的选择步骤(不再 ask_human),
                   LLM 按新任务重填内容并提交。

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
from memory import MemoryStore  # noqa: E402
from smoke_test import FIXTURE, write_fixture  # noqa: E402

MAX_STEPS = 15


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
                                max_steps=MAX_STEPS, memory_dir=mem_dir, replay_confirm=False)

        # ---- 链路1: 首次, 人工介入 + 记忆 ----
        print("\n########## 链路1: 人工介入 + 记忆 ##########")
        await browser.page.goto(fixture_url, wait_until="domcontentloaded")
        agent1 = make_agent()

        async def simulated_human():
            for _ in range(100):
                try:
                    if await browser.page.evaluate("!!document.getElementById('__agent_done_btn__')"):
                        break
                except Exception:  # noqa: BLE001
                    pass
                await asyncio.sleep(0.3)
            await browser.page.locator("a.project", has_text="项目A").click()
            await browser.page.locator("a.module", has_text="模块-支付").click()
            await browser.page.click("#__agent_done_btn__")

        human_task = asyncio.ensure_future(simulated_human())
        answer1 = await agent1.run(TASK1)
        await human_task
        print(f"结果1: {answer1[:60]!r}")
        res1 = await browser.page.evaluate("document.getElementById('result').textContent")
        assert "已提交: e2e标题" in res1, f"链路1提交失败: {res1!r}"

        mem1 = max(MemoryStore(mem_dir).load_all(), key=lambda m: m.get("created", ""))
        acts1 = [s["action"] for s in mem1["steps"]]
        assert mem1["complete"] and "ask_human" in acts1 and "click" in acts1, acts1
        print(f"✔ 链路1: 记忆已保存 {len(acts1)} 步, 含人工介入与操作: {acts1}")

        # ---- 链路2: 相似任务, 记忆回放 ----
        print("\n########## 链路2: 相似任务自动回放 ##########")
        page2 = await browser.context.new_page()
        browser.page = page2
        await page2.goto(fixture_url, wait_until="domcontentloaded")
        agent2 = make_agent()

        answer2 = await agent2.run(TASK2)
        print(f"结果2: {answer2[:60]!r}")
        res2 = await page2.evaluate("document.getElementById('result').textContent")
        assert "已提交: 第二次标题" in res2, f"链路2提交失败: {res2!r}"

        # 回放成功收尾用 record_trace=False, 不应新增记忆文件(运行 2 也未请求人工, 否则会阻塞无人工点击)
        mems_after = MemoryStore(mem_dir).load_all()
        assert len(mems_after) == 1, f"回放成功不应新增记忆, 当前 {len(mems_after)} 份"
        print("✔ 链路2: 记忆自动回放(选择步骤), LLM 按新任务重填内容, 未再请求人工")

        print("\n===== E2E PASS =====")
    finally:
        await browser.close()


TASK1 = ("在需求平台增加一个需求。你先把平台页面打开, 然后请用户人工选择需求属于哪个项目和哪个功能模块"
         "(先调用 ask_human)。人工选完后, 需求标题填 'e2e标题', 描述填 'e2e描述', 最后提交。")
TASK2 = ("在需求平台为项目A的模块-支付增加需求, 需求标题填 '第二次标题', 描述填 '第二次描述', 最后提交。")


if __name__ == "__main__":
    asyncio.run(main())
