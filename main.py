"""Browser Agent 入口。

调试模式: 直接在下方「任务配置」里改 TASK / START_URL 等常量, 保存后运行即可,
不需要命令行传参, 方便打断点调试。
"""

import asyncio
import os

from dotenv import load_dotenv

# 关键: override=True 让 .env 作为唯一事实来源, 防止 shell 环境残留的失效 LLM_API_KEY 遮蔽导致 401
load_dotenv(override=True)


# ==================== 任务配置(调试时直接改这里) ====================

# 任务描述: 自然语言告诉 agent 做什么
TASK = "帮我进行驾照科目一易错题考试，答对5道题就算完成任务"

# 可选: 开始任务前先打开该网址
START_URL = None  # 例如 "https://example.com"

# 是否显示浏览器窗口(否则 headless 后台运行)
HEADED = True

# 最大操作步数(到顶也走总结收尾, 不会生硬中断)
MAX_STEPS = 500

# 空转收尾阈值(见 Agent.md 任务结束机制):
#   停滞分: 活跃动作(click/type/select/enter/goto)做了但页面状态没变 +2, 查看(scroll/read_text) +1
#   STALL_HINT 达到后给模型注入一条提示(已完成就 done, 否则换有效操作)
#   STALL_STOP 提示后仍空转至此值 → 强制收尾并让模型输出最终总结
STALL_HINT = 6
STALL_STOP = 10

# cookie/登录态文件路径(存在则复用, 结束时保存)
LOGIN_STATE = None  # 例如 "session.json"

# --- 网页知识图记忆(见 Agent.md / memory.py) ---
# 是否启用记忆: 新请求时意图检索注入相关网页知识, 任务结束时 LLM 抽取总结写入知识图
ENABLE_MEMORY = True
# 知识图文件目录(存 <dir>/knowledge.json)
MEMORY_DIR = "memories"
# 检索注入的网页知识条数(topK)
TOP_K = 3
# 任务结束后是否用 LLM 抽取页面知识(失败会退化为只存原始证据, 不影响任务)
EXTRACT_KNOWLEDGE = True


def main():
    from openai import AsyncOpenAI

    from agent import BrowserAgent
    from browser import Browser
    from hitl import HumanInTheLoop
    from tools import TOOL_SCHEMAS, ToolRunner

    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        raise SystemExit("缺少 LLM_API_KEY, 请检查 .env 配置")
    llm = AsyncOpenAI(
        api_key=api_key,
        base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"),
    )
    model = os.environ.get("LLM_MODEL", "deepseek-chat")

    async def _run():
        browser = Browser(headless=not HEADED, login_state=LOGIN_STATE)
        try:
            await browser.start()
            print(f"浏览器已启动: {browser.launched_via}", flush=True)
            if START_URL:
                await browser.page.goto(START_URL, wait_until="domcontentloaded")
            hitl = HumanInTheLoop(browser)
            tools = ToolRunner(browser, hitl=hitl)
            agent = BrowserAgent(
                browser=browser,
                llm=llm,
                model=model,
                tools=tools,
                schemas=TOOL_SCHEMAS,
                max_steps=MAX_STEPS,
                memory_dir=MEMORY_DIR if ENABLE_MEMORY else None,
                top_k=TOP_K,
                knowledge_extract=EXTRACT_KNOWLEDGE,
                stall_hint=STALL_HINT,
                stall_stop=STALL_STOP,
            )
            answer = await agent.run(TASK)
            print("\n===== 最终结果 =====")
            print(answer)
            if LOGIN_STATE:
                await browser.context.storage_state(path=LOGIN_STATE)
                print(f"登录态已保存: {LOGIN_STATE}")
        finally:
            await browser.close()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
