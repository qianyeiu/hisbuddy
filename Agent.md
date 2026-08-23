# Agent.md — Browser Agent 设计文档

## 设计哲学

一句话：**LLM 决定"做什么"，Playwright 负责"怎么做"。**

- LLM（DeepSeek）只做决策：看页面状态、选工具、定参数。
- Playwright 只做执行：打开网页、点击、输入、提交、读文本。
- 二者通过一个 `观察 → 思考 → 行动 → 再观察` 的循环协作，不需要图编排、多 Agent、消息队列。

## 为什么用文本快照，不用截图

本机实际可用的 LLM 是 DeepSeek `deepseek-chat`，**纯文本模型、无视觉**。所以页面状态不能用截图喂给它，而是用一段 JS 把页面"翻译"成**带编号的文本快照**：

```
URL: https://example.com
Title: Example Domain
可交互元素:
[0] <a href="https://iana.org/domains/example">Learn more</a>
[1] <input type="text" placeholder="搜索" value="">
--- 页面可见文本(节选) ---
Example Domain ...
```

LLM 从快照里挑 `[index]`，动作 JS 在页面里对 `els[index]` 操作，**不生成 CSS/XPath**。

## 组件职责

| 文件 | 职责 |
|---|---|
| `main.py` | 入口：顶部「任务配置」常量区改值即可运行（便于打断点调试），`load_dotenv(override=True)` 读配置、组装各组件（含 HITL、记忆开关）、打印结果、保存登录态 |
| `browser.py` | 浏览器启动（`channel="chrome"` 兜底）、`COLLECT_JS` 提取可交互元素快照（排除人工介入面板）、`render_observation` 渲染 |
| `tools.py` | 9 个工具的 JSON schema + `ToolRunner` 执行器（JSHandle 按 index 操作真实 DOM）；`ask_human` 调 HITL 录制人工操作；`current_meta/descriptor_for` 供回放/录 trace 用 |
| `agent.py` | Agent Loop：刷新快照 → 调 LLM → 执行工具 → 追加结果；先试记忆回放；把每个动作与人工操作录成语义 trace 存记忆 |
| `prompts.py` | system prompt：元素引用规则、登录/表单/抓取流程、`ask_human` 介入规则、done 收尾 |
| `hitl.py` | 人工介入：注入页面录制 JS + 完成面板，轮询采集人工的点击/输入/下拉/回车/跳转为语义步骤 |
| `memory.py` | 任务记忆：语义 trace 落盘 JSON、按核心意图（首句）做相似度匹配 |
| `replay.py` | 记忆回放：语义目标→当前快照 index 打分匹配，确定性执行导航/选择步骤，遇第一个填内容步骤交给 LLM |

## 页面状态机制（关键）

1. `COLLECT_JS` 在页面里用 `page.evaluate_handle` 执行，返回 `{ els, meta, url, title, text }`：
   - `els`：真实 DOM 元素数组，**由 JSHandle 持有、留在浏览器侧**，动作按 index 定位用；
   - `meta`：纯对象元信息（tag、attrs、文本），序列化到 Python 渲染给 LLM。
   - 可交互元素用**通用启发式**收集，而非白名单枚举：强信号（内建交互标签 `a/button/input/…/li`、交互 `role`、内联 `onclick` 等事件、`tabindex`、`contenteditable`）＋ 弱信号（计算样式 `cursor:pointer/hand`，覆盖 Vue/React 自定义 `<div>` 选项）。去重：**强信号子孙顶替祖先**（`li>a` 留 `a`、`div>button` 留 `button`），**弱信号装饰性子孙不顶替**（如 `div.option>img` 里的图标 img 不顶掉带文本的选项 div），避免导航条/图标重复刷屏、也不丢文本选项。
2. 每个工具动作执行后，`agent.py` 的下一轮迭代会重新 `observe()` 收集最新快照 —— **index 只在当轮有效**，动作之间页面可能已经变化。
3. 输入框用原生 value setter + 派发 `input/change`，兼容 React/Vue 受控组件；密码框的 value 不会写进快照。

## Agent Loop

```
for step in range(max_steps):
    obs = observe()                        # 收集并渲染当前页面状态
    messages.append(obs)
    resp = llm.chat(messages, tools)       # DeepSeek 决策
    if 无 tool_call: return 文本答案
    for tool_call:
        if name == "done": return answer   # 任务完成
        result = run_tool(name, args)      # 执行, 结果(含错误)作为 tool 消息回填
    # 下一轮: 重新观察
```

- 工具执行结果即使失败也作为文本回给 LLM，让它自己调整策略（改 index、换工具、读页面）。
- `max_steps` 默认 20，兜底防止无限循环。
- 每次观察的文本节选默认截断到 8000 字符、元素最多显示 60 个，控制上下文膨胀。

## 工具接口

| 工具 | 说明 |
|---|---|
| `goto(url)` | 打开网址，等 `domcontentloaded` |
| `click(index)` | 滚动到可视区后点击 |
| `type_text(index, text)` | 清空后输入（原生 setter + input/change） |
| `select_option(index, value)` | 下拉框按 value/显示文本选择 |
| `press_enter(index)` | 聚焦后按回车（表单提交） |
| `scroll(direction)` | down/up 一屏，bottom/top 跳到底/顶 |
| `read_text()` | 读取完整页面可见文本（抓取/总结） |
| `ask_human(question)` | 遇到歧义/找不到目标/需人工确认时请求人工介入，阻塞等待人工在浏览器里操作完成后自动继续 |
| `done(answer)` | 任务完成，`answer` 为最终结果 |

## 如何扩展一个新工具

只需动 `tools.py`，加两处：

```python
# 1. 注册 schema(LLM 要能看懂它的用途)
{"type": "function", "function": {
    "name": "my_tool",
    "description": "做什么。",
    "parameters": {"type": "object", "properties": {...}, "required": [...]}}},

# 2. 实现 `_do_<name>`, 用 self._eval(JS, args) 在页面里操作元素
async def _do_my_tool(self, ...):
    ok = await self._eval("""(obj, args) => { ... return true; }""", args)
    if not ok:
        raise ToolError(...)
    return "执行结果状态"
```

`agent.py` 和循环逻辑完全不用改。需要新依赖时再同步更新 `requirements.txt`。

## 人工介入(HITL) 与任务记忆

设计目标：让 agent 能"卡住时请人帮忙、记住怎么做的、下次自动做"。闭环分四块：

### 1. `ask_human` 工具（`tools.py`）
LLM 遇到歧义点（选项目/选模块/不确定内容）时调用 `ask_human(question)`。`_do_ask_human` 调 `HumanInTheLoop.run()` **阻塞等待人工完成**，返回给 LLM 一段"人工操作记录 + 提示 + 继续"文本。之后 Agent Loop 照常重新观察页面继续。

### 2. 人工操作录制（`hitl.py`）
介入时向页面注入两段 JS：
- `RECORDER_JS`：`document` 捕获 `click / input / change / keydown(Enter)`，把目标元素转成语义 descriptor（`{tag, attrs, text}`，与快照 meta 同构），推入 `window.__agent_rec__.events`；连续输入合并成一条 `type`。
- `PANEL_JS`：右上角浮层（问题 + 可选提示 + 完成按钮），`Ctrl+Shift+Enter` 也可置 `done=true`。

`run()` 每 ~250ms 轮询：排空 events、用 `page.url` 变化补 `navigate` 步骤、检测完成标志；导航后 JS 丢失则自动重装。人工操作结束后清理面板，避免混入后续快照。

### 3. 语义 trace 与记忆（`memory.py` / `agent.py`）
`agent._loop` 里每个工具调用都经 `_to_semantic` 转成语义步骤（`goto/click/type/select/enter/scroll`，index 用 `descriptor_for` 换成描述）；`ask_human` 时追加标记 + 人工步骤 + 可选提示。任务完成（或达到步数）时 `MemoryStore.save` 落盘 `memories/<slug>-<ts>.json`，`complete` 标记是否完成。

匹配：`find_best_match` 对新任务分别算与记忆**完整任务**和**核心意图（首句 `desc`）**的 token 重叠召回率，取最大值，完整记忆加分。首句基准避免长任务里的指令性文字稀释相似度。

### 4. 回放（`replay.py`）
命中记忆且确认后，`ReplayEngine.try_replay` 确定性执行：`goto/navigate` 跳转、`click/select/enter` 用 `match_target` 在当前快照里打分找 index 再复用 `ToolRunner` 执行。**遇到第一个 `type`（填内容）步骤即暂停**，把剩余交给 LLM 按新任务重填（用户已确认此策略：导航/选择有记忆价值，内容每次不同）。回放中断则把"执行到第 N 步 + 原因 + 剩余参考"注入上下文，转普通 LLM 循环。

三种结束人工介入：页面完成按钮 / 页面内 `Ctrl+Shift+Enter` / 终端输入 `continue`。

## 本机环境约束（2026-08 实测）

- **浏览器**：headless 默认走 `chromium_headless_shell` 常缺失 → `browser.py` 启动顺序 headless 先试 `channel="chrome"`（系统 Chrome），headed 先试 bundled，失败再换。见 `browser.py::Browser.start`。
- **evaluate 竞态**：新建页面/导航刚结束时 `evaluate_handle` 偶发 `Execution context was destroyed`，`snapshot_handle` 已加重试兜底。
- **LLM 配置**：`.env` 提供 `LLM_API_KEY/LLM_BASE_URL/LLM_MODEL`（DeepSeek，兼容任何 OpenAI 接口）。`main.py` 用 `load_dotenv(override=True)`，避免 shell 环境残留的失效 key 遮蔽 `.env` 导致 401。
- **弹窗**：页面 `alert/confirm` 自动 dismiss，避免挂起。

## 已知局限 / 后续方向

- 无视觉：无法处理依赖截图的场景（验证码、canvas 渲染）。可选：换多模态模型后用 `page.screenshot` 喂图。
- 单页模型：跨 iframe、多标签页未支持；iframe 内容不会进入快照。
- **人工介入期间打开新标签页不跟随**（仍以当前页为准）；导航瞬间的点击事件可能因 JS 随页面销毁而丢失，但跳转本身会被 URL 变化捕获为 `navigate` 步骤，可回放。
- 上下文无压缩：长任务（>30 步）观察历史会膨胀。可选：历史摘要压缩。
- 登录态：`main.py` 的 `LOGIN_STATE` 常量用 Playwright `storage_state` 落盘 cookie，简单可靠但依赖站点本身不注销。
- 记忆匹配是"核心意图 token 重叠"启发式，误匹配时会先询问确认再回放；记忆文件会累积，可手动清理 `memories/`。
