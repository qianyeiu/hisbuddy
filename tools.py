"""工具定义(OpenAI function-calling schema) + 执行器。

执行统一走缓存的最新 JSHandle 按 index 定位真实 DOM 元素：
LLM 从快照里挑 [index], 动作 JS 在页面里对 `els[index]` 操作, 避免生成 CSS/XPath。
动作执行后由 Agent Loop 重新收集快照, 保证下一轮 index 始终有效。
"""

import asyncio
import json
from urllib.parse import urlparse

from browser import COLLECT_JS, render_observation
from hitl import format_steps


class ToolError(Exception):
    pass


# ---- 登录墙检测(方案 B: 自动转人工, 不等 LLM) ----
# 保守启发式, 避免把"改密/个人中心"等带密码框的页面误判为登录墙:
#   - URL 命中: 主机名以 login/signin/passport/sso/logon 开头(如 login.taobao.com、
#     passport.jd.com), 或路径含 /login 等;
#   - 或同一页面同时出现 密码输入框 + 登录类按钮/标题(登录弹窗出现在业务页的场景)。
_LOGIN_HOST_PREFIXES = ("login.", "signin.", "passport.", "sso.", "logon.", "account.", "accounts.", "auth.")
_LOGIN_HOST_BASE = ("login", "signin", "passport", "sso", "logon")
_LOGIN_PATH_PARTS = ("/login", "/signin", "/passport", "/sso", "/logon")
_LOGIN_SUBMIT_TAGS = ("button", "a", "input")
# 按钮/标题文本统一去空白后匹配(淘宝按钮常写"登 录")
_LOGIN_KW = ("登录", "登入", "signin", "login", "logon")


def _compact(text):
    return "".join((text or "").split()).lower()


def _url_hit(u):
    """URL 是否命中登录页模式: 主机名以 login/signin/passport/sso/logon 开头, 或路径含 /login 等。"""
    if not u:
        return False
    try:
        parsed = urlparse(u)
        host = (parsed.netloc or "").lower()
        path = (parsed.path or "").lower()
    except Exception:  # noqa: BLE001
        return False
    if any(host.startswith(p) for p in _LOGIN_HOST_PREFIXES):
        return True
    if (host.split(".")[0] if host else "") in _LOGIN_HOST_BASE:
        return True
    return any(p in path for p in _LOGIN_PATH_PARTS)


def detect_login_wall(data):
    """检测当前页面是否是登录墙(需要人工登录)。返回 None(无需接管)或描述字符串。"""
    if not data:
        return None
    url = data.get("url") or ""
    title = _compact(data.get("title"))
    meta = data.get("meta") or []

    has_pw = any(
        m.get("tag") == "input" and (m.get("attrs") or {}).get("type") == "password"
        for m in meta
    )
    login_btn = any(
        m.get("tag") in _LOGIN_SUBMIT_TAGS
        and any(kw in _compact(m.get("text")) or kw in _compact((m.get("attrs") or {}).get("value"))
                for kw in _LOGIN_KW)
        for m in meta
    )

    if _url_hit(url):
        return f"URL 命中登录页: {url}"

    iframe_src = _iframe_login_hint(data)
    if iframe_src:
        return f"页面内嵌登录 iframe: {iframe_src}"

    if has_pw and login_btn:
        return "页面同时出现密码输入框与登录按钮(登录墙/登录弹窗)"
    if has_pw and any(kw in title for kw in _LOGIN_KW):
        return "页面含密码输入框且标题为登录页"
    return None


def _iframe_login_hint(data):
    """顶层 document 里是否有"可见的登录 iframe"(登录弹窗常以 iframe 嵌 login.* 域)。

    COLLECT_JS 只采顶层元素, 跨域 iframe 内部的密码框/按钮对检测器不可见;
    但 iframe 的 src 本身是强信号 —— 命中登录模式(如 login.taobao.com)即可判定登录墙。
    隐藏 iframe(如 Cookie 存储 / 追踪 / 广告)不算, 避免误报。
    """
    for f in data.get("iframes") or []:
        if isinstance(f, dict):
            if not f.get("visible", True):
                continue
            src = f.get("src", "") or ""
        else:
            src = f or ""
        if _url_hit(src):
            return src
    return None


# ego_lite 后端动作 JS(locator 定位; 与 chrome 的 els[index] 句柄路径平行)
# arg = {loc, ...}; 经 EgoPage.evaluate 包装成 `(fn)(arg)` 执行, 返回 true/false。
EGO_ACTION_JS = {
    "click": """(arg) => {
        const el = document.querySelector(arg.loc);
        if (!el) return false;
        el.scrollIntoView({block: 'center', inline: 'center'});
        const a = (el.tagName === 'A' ? el : el.closest('a'));
        const t = a && a.target ? String(a.target).trim().toLowerCase() : '';
        if (a && (t === '_blank' || t === '_top' || t === '_parent')) a.target = '_self';
        el.click();
        return true;
    }""",
    "type_text": """(arg) => {
        const el = document.querySelector(arg.loc);
        if (!el) return false;
        el.focus();
        if (el.isContentEditable) {
            el.textContent = arg.text;
        } else if (el instanceof HTMLTextAreaElement || el instanceof HTMLInputElement) {
            // 原生 value setter, 兼容 React/Vue 受控组件
            const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
            const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
            if (setter) setter.call(el, arg.text); else el.value = arg.text;
        } else {
            el.textContent = arg.text;
        }
        el.dispatchEvent(new Event('input', {bubbles: true}));
        el.dispatchEvent(new Event('change', {bubbles: true}));
        return true;
    }""",
    "select_option": """(arg) => {
        const el = document.querySelector(arg.loc);
        if (!el) return false;
        const opts = el.options || [];
        const opt = [...opts].find(o => o.value === arg.value || (o.textContent || '').trim() === arg.value);
        if (!opt) return false;
        el.value = opt.value;
        el.dispatchEvent(new Event('change', {bubbles: true}));
        return true;
    }""",
    "focus": """(arg) => {
        const el = document.querySelector(arg.loc);
        if (!el) return false;
        el.focus();
        return true;
    }""",
}
EGO_SCROLL_JS = """(direction) => {
    if (direction === 'bottom') window.scrollTo(0, document.body.scrollHeight);
    else if (direction === 'top') window.scrollTo(0, 0);
    else window.scrollBy({top: direction === 'down' ? 700 : -700});
    return true;
}"""
# render_observation 每页最多展示的元素数; ego 的 index→loc 编号必须与之逐行对齐
MAX_RENDER_ELEMENTS = 200

# ---- run_script 语义批动作(locator 定位, 不依赖 [index] 编号) ----
RUN_SCRIPT_MAX_STEPS = 15   # 一批最多多少步
RUN_SCRIPT_STEP_SLEEP = 0.35  # 每步 DOM 变更后的小等待(重渲染/异步跳转落定)
_LOCATE_MAX_SCREENS = 8    # click/type/select 前若目标未在 DOM 中, 自动向下滚多少屏找
_LOCATE_RETRY_S = 0.5      # 每屏之间的等待


def _target_fields(e):
    """meta 条目 → 各"语义字段"的文本(供按文本/占位符/属性模糊定位)。"""
    attrs = e.get("attrs") or {}
    return {
        "text": (e.get("text") or "").strip(),
        "aria-label": (attrs.get("aria-label") or "").strip(),
        "placeholder": (attrs.get("placeholder") or "").strip(),
        "name": (attrs.get("name") or "").strip(),
        "value": (attrs.get("value") or "").strip(),
        "title": (attrs.get("title") or "").strip(),
        "type": (attrs.get("type") or "").strip(),
    }


def _closeness(value, needle):
    """一条字段值对一个目标的贴合度: 0 全等 / 1 字段值含目标 / 2 目标含字段值(元素文本较短) / 99 不匹配。"""
    value, needle = value.lower(), needle.lower()
    if not needle:
        return 99
    if value == needle:
        return 0
    if needle in value:
        return 1
    if value and value in needle:
        return 2
    return 99


def _match_target(meta, target, which=1):
    """在 meta 里按"语义目标"找元素, 返回命中条目(含 .loc)。

    target 是 str:  模糊匹配 text/aria-label/placeholder/name/value/title 任一子串;
    target 是 dict: 每个键都要求命中(text/label/aria-label/placeholder/name/value/type/title;
                   label 兼看 text/aria-label/title)。
    排位: 贴合度(closeness)越小越好, 同贴合度时可见文本越短越"具体"(按钮>卡片), 再按 DOM 序。
    which: 同分条目里取第几个(1-based, 页面有多个相同按钮时用)。
    """
    if not isinstance(meta, list):
        return None
    if isinstance(target, dict):
        specs = {}
        for k, v in target.items():
            v = str(v or "").strip()
            if not v:
                continue
            specs.setdefault(k, []).append(v)
        if not specs:
            return None
    else:
        specs = {"*": [str(target or "").strip()]}
        if not specs["*"][0]:
            return None
    candidates = []
    for idx, e in enumerate(meta):
        f = _target_fields(e)
        best = 99
        if "*" in specs:
            for needle in specs["*"]:
                best = min(best, min(_closeness(f[fld], needle) for fld in
                                     ("text", "aria-label", "placeholder", "name", "value", "title")))
        else:
            best = 0  # dict 多键要求全部命中 → 逐键求贴合度并取最差
            invalid = False
            for k, needles in specs.items():
                fields = ("text", "aria-label", "title") if k == "label" else (k,)
                if k not in f:  # 未知键(meta 无此字段)不参与匹配 → 视为不命中
                    fields = ()
                for needle in needles:
                    field_best = min(_closeness(f[fld], needle) for fld in fields) if fields else 99
                    if field_best >= 99:
                        invalid = True
                    else:
                        best = max(best, field_best)
            if invalid:
                continue
        if best < 99:
            candidates.append((best, len(f["text"]), idx, e))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    w = max(1, int(which or 1))
    # which 越界 → 视为"找不到"(宁可不点也不要点错第 N 个)
    return candidates[w - 1][3] if w <= len(candidates) else None


def _target_label(target):
    """语义目标 → 人类可读的一句话(日志/报错用)。"""
    if isinstance(target, str):
        return repr(target.strip())
    if isinstance(target, dict):
        parts = [f"{k}={v!r}" for k, v in target.items() if str(v or "").strip()]
        return "{" + ", ".join(parts) + "}"
    return repr(target)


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
        "name": "run_script",
        "description": (
            "一次在浏览器里连续执行一小段操作脚本(通常 2~8 步, 可到 15 步)。"
            "关键: 元素用「语义目标」定位——传按钮/链接/选项的可见文本、输入框的 placeholder / aria-label / name / 当前 value, "
            "由系统在页面里现查现点(找不到会自动向下滚动页面继续找), 不需要也不接受 [index] 编号。"
            "适合把一段连贯动作合成一次完成: 打开搜索页→输入关键词→回车→点某条结果; 或填表单→提交。"
            "任一步失败会立即中断并回报在第几步、缺什么, 你再按最新页面状态补救。"
            "仅两种情况退回单动作 index 工具: (a) 页面上有两个以上相同文本无法用 which 区分或意图很含糊; (b) 只做一个动作。"),
        "parameters": {"type": "object", "properties": {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "description": "按序执行的一步。每步必有 op。",
                    "properties": {
                        "op": {"type": "string",
                               "description": "动作类型: goto(跳转) / click(点击) / type(输入文本, 覆盖原值) / "
                                              "select(下拉选择) / press(按键, 如 Enter/Backspace/Escape) / "
                                              "scroll(滚动, 配 direction: down/up/bottom/top) / sleep(等待 ms)"},
                        "url": {"type": "string", "description": "goto 用: 完整 URL(含协议)"},
                        "target": {"description": "click/type/select 用: 元素的语义目标。字符串=匹配可见文本或 "
                                                  "placeholder/aria-label/name/value(子串即可); 也可用对象 {text/label/"
                                                  "placeholder/name/value/type} 精确指定多个约束, 全部命中才选中。"},
                        "text": {"type": "string", "description": "type 用: 要输入的文本"},
                        "value": {"type": "string", "description": "select 用: 选项的 value 或显示文本"},
                        "which": {"type": "integer", "description": "命中多个相同文本时取第几个(默认 1)"},
                        "key": {"type": "string", "description": "press 用: 按键名(Enter/Backspace/Tab/Escape/ArrowDown 等)"},
                        "direction": {"type": "string", "description": "scroll 用: down/up/bottom/top"},
                        "ms": {"type": "integer", "description": "sleep 用: 等待毫秒"},
                    },
                    "required": ["op"],
                },
            }},
            "required": ["steps"],
        }}},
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
        self._index_locs = {}  # 全局 index → (Page, loc); 仅 ego 后端用(locator 定位)
        self.last_script_ops = []  # 最近一次 run_script 实际执行的步骤(agent 记忆采集用)

    async def observe(self):
        """收集所有页面(主页面+子页面), 返回渲染后的观察字符串(给 LLM 看)。"""
        page = self.browser.page
        # 等可能的跳转/重渲染落定
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:  # noqa: BLE001
            pass
        await page.wait_for_timeout(300)
        page_map, all_data = await self.browser.snapshot_all()
        self._handles = [h for _, _, h in all_data]
        # 直接用 page 对象映射 handle, 无需 URL 匹配
        self._handle_map = {p: h for p, _, h in all_data}
        if self.browser.backend == "ego_lite":
            # ego 用 locator 定位: 编号必须与 render_observation 展示的全局编号一致。
            # (chrome 的 page_map 是全量元素编号, 与多页展示编号存在既有错位, 不复刻。)
            self._build_index_maps(all_data)
        else:
            self._page_map = page_map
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

    def obstacle_hint(self):
        """当前主页面是否命中登录墙等需人工介入的障碍。返回 None 或描述字符串。

        observe() 之后调用(读当前快照, 不重新收集)。
        """
        return detect_login_wall(self._data)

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

    def _build_index_maps(self, all_data):
        """构建渲染编号一致的 全局 index → (page, loc) 映射(ego 专用)。

        与 render_observation 的多页编号逐行一致: 跨页累计 gi, 每页最多展示
        MAX_RENDER_ELEMENTS 个(超出部分不编号 —— LLM 看不到也就不会去点)。
        """
        self._page_map = {}
        self._index_locs = {}
        gi = 0
        for page, d, _ in all_data:
            shown = 0
            for m in d.get("meta", []):
                if shown >= MAX_RENDER_ELEMENTS:
                    break
                self._page_map[gi] = page
                self._index_locs[gi] = (page, m.get("loc"))
                gi += 1
                shown += 1

    async def _ego_action(self, op, index, page=None, extra=None):
        """在 ego 后端用 locator 执行动作。op ∈ EGO_ACTION_JS; extra 为附加参数。"""
        entry = self._index_locs.get(index)
        if not entry:
            raise ToolError(f"index {index} 不在当前快照中(需先 observe)")
        loc = entry[1]
        if not loc:
            raise ToolError(f"index {index} 无法生成 locator, 不能执行动作")
        arg = {"loc": loc}
        if extra:
            arg.update(extra)
        if page is None:
            page = entry[0]
        ok = await page.evaluate(EGO_ACTION_JS[op], arg)
        if not ok:
            raise ToolError(f"index {index} 对应元素未找到或不可操作(loc={loc})")
        return True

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

    # ---- run_script: 语义定位 + 页面内批执行 ----

    def _coll_expr(self):
        """把 COLLECT_JS(箭头函数字面量)包成返回可序列化字段的表达式字符串, 双后端统一。"""
        return (
            "(() => { const r = (" + COLLECT_JS + ")(); "
            "return {url: r.url, title: r.title, text: r.text, meta: r.meta, iframes: r.iframes}; })()"
        )

    async def _fresh_data(self, page):
        """重新在目标页收集一份快照数据(dict)。run_script 每步现查现定位, 不依赖缓存句柄。"""
        if self.browser.backend == "ego_lite":
            return await page.evaluate(self._coll_expr())
        handle = await page.evaluate_handle(COLLECT_JS)
        return await handle.json_value()

    async def _page_scroll(self, page, direction):
        expr = f"({EGO_SCROLL_JS})({json.dumps(direction)})"
        return await page.evaluate(expr)

    async def _locate(self, page, target, which=1):
        """按语义目标在当前页定位元素。目标还未进 DOM(lazy/虚拟列表)时自动向下滚动找几屏。"""
        which = max(1, int(which or 1))
        for screen in range(_LOCATE_MAX_SCREENS + 1):
            data = await self._fresh_data(page)
            m = _match_target(data.get("meta") or [], target, which)
            if m:
                return m, data
            if screen >= _LOCATE_MAX_SCREENS:
                break
            await self._page_scroll(page, "down")
            await asyncio.sleep(_LOCATE_RETRY_S)
        which_s = f"的第 {which} 个" if which > 1 else ""
        raise ToolError(
            f"找不到目标 {_target_label(target)}{which_s}(已检查当前页并向下滚动 {_LOCATE_MAX_SCREENS} 屏)"
        )

    async def _exec_action_js(self, page, op_key, arg):
        """按 loc 执行 EGO_ACTION_JS 里的某个动作, 返回 bool。表达式整体内联, 双后端通用。"""
        expr = f"({EGO_ACTION_JS[op_key]})({json.dumps(arg)})"
        return await page.evaluate(expr)

    async def _do_run_script(self, steps):
        """执行一小段语义动作脚本(见 schema)。任一步失败即中断并回报, 由 LLM 补救。"""
        if not isinstance(steps, list) or not steps:
            raise ToolError("run_script 需要非空 steps 数组")
        if len(steps) > RUN_SCRIPT_MAX_STEPS:
            raise ToolError(f"steps 一批最多 {RUN_SCRIPT_MAX_STEPS} 步, 收到 {len(steps)} 步, 请拆成多批")
        page = self.browser.page
        self.last_script_ops = []
        executed = []

        def _brief(o):
            if o["op"] == "goto":
                return f"打开 {o.get('url','')}"
            if o["op"] in ("click", "type", "select"):
                return f"{o['op']} {o.get('label') or o.get('target')}"
            if o["op"] == "press":
                return f"按键 {o.get('key')}"
            if o["op"] == "scroll":
                return f"滚动 {o.get('direction')}"
            if o["op"] == "sleep":
                return f"等待 {o.get('ms')}ms"
            return o["op"]

        failed = None
        for i, st in enumerate(steps):
            if not isinstance(st, dict):
                failed = f"第 {i + 1} 步不是对象"
                break
            op = st.get("op")
            rec = {"op": op}
            try:
                if op == "goto":
                    url = (st.get("url") or "").strip()
                    if not url.startswith(("http://", "https://")):
                        raise ToolError(f"goto 需要完整 http(s) URL, 收到 {url!r}")
                    await self._do_goto(url)
                    rec["url"] = self.browser.page.url
                elif op == "sleep":
                    ms = int(st.get("ms") or 300)
                    rec["ms"] = ms
                    await asyncio.sleep(max(0, ms) / 1000.0)
                elif op == "press":
                    key = str(st.get("key") or "Enter")
                    rec["key"] = key
                    await page.keyboard.press(key)
                elif op == "scroll":
                    direction = str(st.get("direction") or "down")
                    rec["direction"] = direction
                    await self._page_scroll(page, direction)
                    await asyncio.sleep(RUN_SCRIPT_STEP_SLEEP)
                elif op in ("click", "type", "select"):
                    target = st.get("target")
                    if target is None:
                        raise ToolError(f"{op} 需要 target(可见文本或 placeholder 等)")
                    m, data = await self._locate(page, target, which=st.get("which") or 1)
                    keymap = {"click": "click", "type": "type_text", "select": "select_option"}
                    arg = {"loc": m["loc"]}
                    if op == "type":
                        arg["text"] = str(st.get("text") or "")
                    elif op == "select":
                        arg["value"] = str(st.get("value") or "")
                    ok = await self._exec_action_js(page, keymap[op], arg)
                    if not ok:
                        raise ToolError(f"已定位到目标但动作执行失败(loc={m.get('loc')})")
                    text = (m.get("text") or "").strip()
                    label = text[:40] or (m.get("attrs") or {}).get("aria-label", "")[:40] or _target_label(target)
                    rec["target"] = _target_label(target)
                    rec["label"] = label
                    if op == "type":
                        rec["text"] = str(st.get("text") or "")
                    elif op == "select":
                        rec["value"] = str(st.get("value") or "")
                    rec["url"] = (data or {}).get("url") or self.browser.page.url
                    await asyncio.sleep(RUN_SCRIPT_STEP_SLEEP)
                else:
                    raise ToolError(f"未知 op: {op!r}(支持 goto/sleep/press/scroll/click/type/select)")
            except Exception as e:  # noqa: BLE001 任一步失败 → 中断整批, 交给 LLM 补救
                failed = f"第 {i + 1} 步 {op} 失败: {e}"
                break
            executed.append(rec)

        self.last_script_ops = executed
        if failed is not None:
            done = " → ".join(_brief(o) for o in executed) or "(尚未执行任何一步)"
            return (f"[脚本中断于第 {i + 1} 步] {failed}\n"
                    f"已完成: {done}\n"
                    "请基于最新页面状态继续: 可改小步数/换更精确的 target 重试, 或退回 index 工具单步操作。")
        return "已连续执行 " + str(len(executed)) + " 步: " + " → ".join(_brief(o) for o in executed)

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
        if self.browser.backend != "ego_lite":
            # 等待自动跳转: 监听 URL 变化,最多等 3 秒
            # 适用于 meta refresh 和 JS 跳转
            # (ego 的 gotoUrl 已等加载; JS 跳转由下一轮 observe 捕获, 省掉 ~10 次子进程)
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
        if self.browser.backend == "ego_lite":
            await self._ego_action("click", index)
            return f"已点击 [{index}]"
        page = self._page_map.get(index, self.browser.page)
        ok = await self._eval(
            """(obj, index) => {
                const el = obj.els[index];
                if (!el) return false;
                el.scrollIntoView({block: 'center', inline: 'center'});
                const a = (el.tagName === 'A' ? el : el.closest('a'));
                const t = a && a.target ? String(a.target).trim().toLowerCase() : '';
                if (a && (t === '_blank' || t === '_top' || t === '_parent')) a.target = '_self';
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
        if self.browser.backend == "ego_lite":
            await self._ego_action("type_text", index, extra={"text": text})
            return f"已向 [{index}] 输入文本"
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
        if self.browser.backend == "ego_lite":
            await self._ego_action("select_option", index, extra={"value": value})
            return f"已为 [{index}] 选择 {value}"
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
        if self.browser.backend == "ego_lite":
            page = self._index_locs.get(index, (self.browser.page, None))[0]
            await self._ego_action("focus", index)
            await page.keyboard.press("Enter")
            return f"已在 [{index}] 上按回车"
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
        if self.browser.backend == "ego_lite":
            await self.browser.page.evaluate(EGO_SCROLL_JS, direction)
            await asyncio.sleep(0.3)
            return f"已滚动 {direction}"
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
        page_map, all_data = await self.browser.snapshot_all()
        self._handles = [h for _, _, h in all_data]
        self._handle_map = {p: h for p, _, h in all_data}
        if self.browser.backend == "ego_lite":
            self._build_index_maps(all_data)
        else:
            self._page_map = page_map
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
