"""工具定义(OpenAI function-calling schema) + 执行器。

执行统一走缓存的最新 JSHandle 按 index 定位真实 DOM 元素：
LLM 从快照里挑 [index], 动作 JS 在页面里对 `els[index]` 操作, 避免生成 CSS/XPath。
动作执行后由 Agent Loop 重新收集快照, 保证下一轮 index 始终有效。
"""

import asyncio

from browser import render_observation
from hitl import format_steps


class ToolError(Exception):
    pass


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "goto",
        "description": "打开一个新网址(会等待页面加载完成)。",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "完整 URL, 需含协议, 如 https://example.com"}},
            "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "click",
        "description": "点击当前页面上编号为 index 的元素。",
        "parameters": {"type": "object", "properties": {
            "index": {"type": "integer", "description": "可交互元素列表中的编号"}},
            "required": ["index"]}}},
    {"type": "function", "function": {
        "name": "type_text",
        "description": "向编号为 index 的输入框输入文本(会先清空原内容)。",
        "parameters": {"type": "object", "properties": {
            "index": {"type": "integer", "description": "输入框元素编号"},
            "text": {"type": "string", "description": "要输入的文本"}},
            "required": ["index", "text"]}}},
    {"type": "function", "function": {
        "name": "select_option",
        "description": "为编号为 index 的下拉框选择选项(可用 value 或选项显示文本)。",
        "parameters": {"type": "object", "properties": {
            "index": {"type": "integer"},
            "value": {"type": "string", "description": "选项的 value 或显示文本"}},
            "required": ["index", "value"]}}},
    {"type": "function", "function": {
        "name": "press_enter",
        "description": "在编号为 index 的元素上按回车(常用于提交表单)。",
        "parameters": {"type": "object", "properties": {
            "index": {"type": "integer"}},
            "required": ["index"]}}},
    {"type": "function", "function": {
        "name": "scroll",
        "description": "滚动页面。direction: down/up 滚动一屏, bottom/top 跳到底/顶。",
        "parameters": {"type": "object", "properties": {
            "direction": {"type": "string", "enum": ["down", "up", "bottom", "top"]}},
            "required": ["direction"]}}},
    {"type": "function", "function": {
        "name": "read_text",
        "description": "读取当前页面完整可见文本(用于抓取数据/总结/排查页面内容)。",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "ask_human",
        "description": "遇到自己无法决策或找不到目标元素的情况(例如不知道选哪个项目/功能模块、需要人工确认内容或操作)时, 请求人工直接在浏览器里操作。人工操作完成后会自动继续, 你会收到操作记录与最新页面状态。",
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "向人工提出的具体问题, 例如 '请选择需求对应的项目'"}},
            "required": ["question"]}}},
    {"type": "function", "function": {
        "name": "done",
        "description": "任务完成, 附带最终答案。调用后 Agent 结束。",
        "parameters": {"type": "object", "properties": {
            "answer": {"type": "string", "description": "最终结果: 抓取到的数据 / 登录结果 / 页面总结"}},
            "required": ["answer"]}}},
]


class ToolRunner:
    def __init__(self, browser, hitl=None):
        self.browser = browser
        self.hitl = hitl                    # HumanInTheLoop, ask_human 用
        self.last_human_steps = []          # 最近一次 ask_human 录到的人工操作
        self.last_human_note = ""
        self._handle = None  # 当前页元素 JSHandle
        self._data = None    # 序列化后的元信息
        self._page_map = {}  # 全局元素 index → Page 映射(多页面)
        self._handle_map = {}  # Page → JSHandle 映射(供多页面动作路由)
        self._handles = []   # 所有页面的 JSHandle 列表

    async def observe(self):
        """收集所有页面(主页面+子页面), 返回渲染后的观察字符串(给 LLM 看)。"""
        page = self.browser.page
        # 等可能的跳转/重渲染落定
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:  # noqa: BLE001
            pass
        await page.wait_for_timeout(300)
        self._page_map, all_data = await self.browser.snapshot_all()
        self._handles = [h for _, _, h in all_data]
        # 直接用 page 对象映射 handle, 无需 URL 匹配
        self._handle_map = {p: h for p, _, h in all_data}
        # 主数据/句柄取当前活动页(browser.page), 兜底取第一个。
        # 注意: 不能用 all_data[0] —— pages 里有开局空白页/历史弹窗时它可能不是活动页。
        self._data, self._handle = self._pick_primary(all_data)
        # 渲染: 用 page.url 作为标签
        render_data = [(p.url, d) for p, d, _ in all_data]
        return render_observation(render_data)

    def _pick_primary(self, all_data):
        """从 snapshot_all 结果里挑"主"数据/句柄: 优先当前活动页(browser.page)。

        all_data 顺序由 browser.pages 决定, 前面可能有开局空白页/已关闭但未清理的页;
        而 current_meta/descriptor_for/current_url/默认动作(不带 target_page 的 _eval)都走 _data/_handle,
        它们必须对应 agent 正在操作的页面, 否则语义录制/采集会拿到错误的页面对应。
        """
        if not all_data:
            return None, None
        for p, d, h in all_data:
            if p is self.browser.page:
                return d, h
        return all_data[0][1], all_data[0][2]

    def observation_signature(self):
        """当前快照的稳定签名, 供循环层判断页面是否真的发生了变化。

        observe() 之后调用。内容 = URL + 标题 + 各交互元素 (tag, text, attrs) + 页面文本前 300 字符。
        交互元素能反映结构性变化(选项消失/新按钮出现), 文本节选能反映标签页切换等内容变化;
        只取前 300 字符避免实时时钟/计数等高频抖动导致永远判为"有变化"。
        """
        d = self._data or {}
        parts = [str(d.get("url", "")), str(d.get("title", ""))]
        for m in d.get("meta", []):
            parts.append("|".join([
                str(m.get("tag", "")),
                str(m.get("text", "")),
                repr(sorted((m.get("attrs") or {}).items())),
            ]))
        parts.append((d.get("text", "") or "").replace("\n", " ")[:300])
        return hash(tuple(parts))

    def current_meta(self):
        """当前快照的元素元信息列表(供语义录制/测试用)。"""
        return (self._data or {}).get("meta", [])

    def current_url(self):
        """当前主页面(浏览器活动页)的 URL, 供知识图采集。observe() 之后有效。"""
        return (self._data or {}).get("url", "")

    def current_title(self):
        """当前主页面标题, 供知识图采集。observe() 之后有效。"""
        return (self._data or {}).get("title", "")

    def descriptor_for(self, index):
        """index → 语义 descriptor(供 trace 录制)。读当前快照, 不重新收集。"""
        meta = self.current_meta()
        if not isinstance(index, int) or not (0 <= index < len(meta)):
            return None
        return meta[index]

    async def _eval(self, fn_js, arg, target_page=None):
        """在缓存的 JSHandle 上执行动作。句柄失效(页面已导航)时自动重新收集再重试一次。
        target_page: 指定在哪个页面执行(多页面路由), 为 None 时使用主页面。
        """
        if not self._handles:
            await self.observe()
        # 通过 _handle_map 直接找到目标页面的 handle
        handle = self._handle_map.get(target_page, self._handle) if target_page else self._handle
        try:
            return await handle.evaluate(fn_js, arg)
        except Exception:  # noqa: BLE001
            await self.observe()
            # 重试同样按 target_page 路由, 不能固定落到主页面句柄上
            handle = self._handle_map.get(target_page, self._handle) if target_page else self._handle
            return await handle.evaluate(fn_js, arg)

    async def run(self, name, args):
        """执行工具, 返回给 LLM 的状态文本(不含快照, 快照由 Agent Loop 每轮追加)。"""
        handler = getattr(self, f"_do_{name}", None)
        if handler is None:
            return f"未知工具: {name}"
        if not isinstance(args, dict):
            args = {}
        try:
            return await handler(**args)
        except ToolError as e:
            return f"执行失败: {e}"
        except Exception as e:  # noqa: BLE001
            return f"执行异常: {type(e).__name__}: {e}"

    # ---- 工具实现 ----

    async def _do_goto(self, url):
        await self.browser.page.goto(url, wait_until="domcontentloaded", timeout=30000)
        # 等待自动跳转: 监听 URL 变化,最多等 3 秒
        # 适用于 meta refresh 和 JS 跳转
        await self._wait_for_redirect(timeout=3000)
        return f"已打开 {self.browser.page.url}"

    async def _wait_for_redirect(self, timeout=3000):
        """等待页面自动跳转完成。

        监听 URL 变化,如果在 timeout 内发生跳转,等待新页面加载完成。
        """
        import time
        start_url = self.browser.page.url
        start_time = time.time()
        check_interval = 0.3  # 每 300ms 检查一次

        while (time.time() - start_time) * 1000 < timeout:
            await self.browser.page.wait_for_timeout(int(check_interval * 1000))
            current_url = self.browser.page.url
            # URL 发生变化 = 发生了跳转
            if current_url != start_url:
                # 等待新页面加载完成
                try:
                    await self.browser.page.wait_for_load_state("domcontentloaded", timeout=10000)
                    await self.browser.page.wait_for_load_state("load", timeout=5000)
                except Exception:
                    pass  # 超时也继续,可能已经加载得差不多了
                # 继续检查是否还有后续跳转(链式跳转)
                start_url = current_url
                start_time = time.time()  # 重置计时器

    async def _do_click(self, index):
        page = self._page_map.get(index, self.browser.page)
        ok = await self._eval(
            """(obj, index) => {
                const el = obj.els[index];
                if (!el) return false;
                el.scrollIntoView({block: 'center', inline: 'center'});
                el.click();
                return true;
            }""",
            index,
            target_page=page,
        )
        if not ok:
            raise ToolError(f"index {index} 不存在或不可点击")
        return f"已点击 [{index}]"

    async def _do_type_text(self, index, text):
        page = self._page_map.get(index, self.browser.page)
        ok = await self._eval(
            """(obj, args) => {
                const [index, text] = args;
                const el = obj.els[index];
                if (!el) return false;
                el.focus();
                if (el.isContentEditable) {
                    el.textContent = text;
                } else if (el instanceof HTMLTextAreaElement || el instanceof HTMLInputElement) {
                    // 原生 value setter, 兼容 React/Vue 受控组件
                    const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
                    const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
                    if (setter) setter.call(el, text); else el.value = text;
                } else {
                    el.textContent = text;
                }
                el.dispatchEvent(new Event('input', {bubbles: true}));
                el.dispatchEvent(new Event('change', {bubbles: true}));
                return true;
            }""",
            [index, text],
            target_page=page,
        )
        if not ok:
            raise ToolError(f"index {index} 不是可输入元素")
        return f"已向 [{index}] 输入文本"

    async def _do_select_option(self, index, value):
        page = self._page_map.get(index, self.browser.page)
        ok = await self._eval(
            """(obj, args) => {
                const [index, value] = args;
                const el = obj.els[index];
                if (!el) return false;
                const opts = el.options || [];
                const opt = [...opts].find(o => o.value === value || (o.textContent || '').trim() === value);
                if (!opt) return false;
                el.value = opt.value;
                el.dispatchEvent(new Event('change', {bubbles: true}));
                return true;
            }""",
            [index, value],
            target_page=page,
        )
        if not ok:
            raise ToolError(f"index {index} 不是下拉框, 或找不到选项 {value}")
        return f"已为 [{index}] 选择 {value}"

    async def _do_press_enter(self, index):
        page = self._page_map.get(index, self.browser.page)
        ok = await self._eval(
            """(obj, index) => {
                const el = obj.els[index];
                if (!el) return false;
                el.focus();
                return true;
            }""",
            index,
            target_page=page,
        )
        if not ok:
            raise ToolError(f"index {index} 不存在")
        await page.keyboard.press("Enter")
        return f"已在 [{index}] 上按回车"

    async def _do_scroll(self, direction):
        await self._eval(
            """(obj, dir) => {
                if (dir === 'bottom') window.scrollTo(0, document.body.scrollHeight);
                else if (dir === 'top') window.scrollTo(0, 0);
                else window.scrollBy({top: dir === 'down' ? 700 : -700});
                return true;
            }""",
            direction,
        )
        await asyncio.sleep(0.3)
        return f"已滚动 {direction}"

    async def _do_read_text(self):
        self._page_map, all_data = await self.browser.snapshot_all()
        self._handles = [h for _, _, h in all_data]
        self._handle_map = {p: h for p, _, h in all_data}
        self._data, self._handle = self._pick_primary(all_data)
        parts = []
        for page, data, _ in all_data:
            parts.append(f"[页面: {page.url}]\n{data['text']}")
        return "页面文本:\n" + "\n\n".join(parts)

    async def _do_ask_human(self, question):
        if self.hitl is None:
            return "人工介入组件未配置(hitl=None), 无法请求人工"
        steps, note = await self.hitl.run(question)
        self.last_human_steps = steps
        self.last_human_note = note
        lines = format_steps(steps)
        msg = "已由人工在浏览器里完成操作。人工操作记录:\n" + (lines or "  (无操作)")
        if note:
            msg += f"\n人工提示: {note}"
        msg += "\n(页面状态已更新, 请基于最新页面继续下一步)"
        return msg

    async def _do_done(self, answer):
        return f"DONE:{answer}"
