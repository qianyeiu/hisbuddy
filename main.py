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
TASK = "帮我考试，考试地址是https://ilearning.huawei.com/iexam/100000/examInfo?examId=1975"

# 可选: 开始任务前先打开该网址
START_URL = None  # 例如 "https://example.com"

# 是否显示浏览器窗口(否则 headless 后台运行)
HEADED = True

# 最大操作步数
MAX_STEPS = 100

# cookie/登录态文件路径(存在则复用, 结束时保存)
LOGIN_STATE = None  # 例如 "session.json"

# --- 任务记忆与人工介入 ---
# 是否启用任务记忆(完成/中断时落盘 MEMORY_DIR, 下次相似任务自动回放)
ENABLE_MEMORY = True
# 记忆文件目录
MEMORY_DIR = "memories"
# 匹配到记忆时, 是否每次先在终端询问确认再自动执行
REPLAY_CONFIRM = True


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
                replay_confirm=REPLAY_CONFIRM,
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
