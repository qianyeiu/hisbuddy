"""ego_lite 浏览器后端: EgoBrowser + EgoPage 鸭子类型代理。

驱动方式与 Playwright 完全不同: 每次操作都是一次 `ego-browser nodejs` 子进程
(heredoc), 进程之间不保留任何句柄/状态; 页面内执行 JS 靠 ego 预置的 `js()` helper,
且只能在"当前 tab"上运行。因此:

- 元素定位不用 JSHandle/els[index], 而用快照时生成的唯一 CSS locator(meta[i].loc);
- EgoPage 缓存 url / is_closed 供 hitl 同步读取, 每次异步操作(evaluate/goto/pressKey)
  在同一 heredoc 里经 pageInfo() 顺带刷新缓存;
- `page` = 固定主 tab(复用已有任务空间 tab / 兜底新建), 不随 currentTab 漂移,
  保证 tools._pick_primary 的 `p is self.browser.page` 恒等判断成立;
- 输出协议: 每个 heredoc 末尾 cliLog(JSON.stringify(RESULT)); ego 的 cliLog 走
  stderr(实测), 解析时扫描 stderr 的最后一个可解析 JSON 行, stdout 兜底。

对外呈现与 browser.Browser 一致的面:
  .backend / .headless / .context / .launched_via / .pages / .page
  .start() / .snapshot_all() -> (page_map, all_data=[(EgoPage, data, None), ...]) / .close()
"""

import asyncio
import json

from browser import COLLECT_JS

# 任务空间里不该被当作业务页面的内部页面前缀(about:blank 是初始页, 算业务页面)
_INTERNAL_PREFIXES = ("chrome://", "edge://", "devtools://", "chrome-extension://")


def _is_internal_url(url):
    if not url:
        return False
    if url.startswith(_INTERNAL_PREFIXES):
        return True
    if url.startswith("about:") and url != "about:blank":
        return True
    return False


# COLLECT_JS 是箭头函数字面量(不会自执行), 且返回的 els 是 DOM 节点数组不可序列化。
# 包一层 IIFE 执行并只留可序列化字段(含 iframes —— 登录墙检测依赖顶层可见 iframe 的 src)。
def _collect_expr():
    return (
        "(() => { const r = (" + COLLECT_JS + ")(); "
        "return {url: r.url, title: r.title, text: r.text, meta: r.meta, iframes: r.iframes}; })()"
    )


_COLLECT_EXPR = _collect_expr()


def _extract_json(stderr, stdout):
    """从输出里取最后一个可解析的 JSON 行。cliLog 走 stderr(实测), stdout 兜底。"""
    for stream in (stderr, stdout):
        for line in reversed(stream.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except Exception:  # noqa: BLE001
                continue
    return None


def _start_body():
    return (
        "  const tabs = await listTabs();\n"
        "  RESULT = tabs.map(t => ({\n"
        "    targetId: t.targetId, url: t.url || '', title: t.title || '',\n"
        "    active: !!t.active, index: t.index,\n"
        "  }));"
    )


def _open_blank_body():
    return (
        "  const r = await openOrReuseTab('about:blank', { wait: true, timeout: 20 });\n"
        "  let info = {};\n"
        "  try { info = await pageInfo(); } catch (e) {}\n"
        "  RESULT = { targetId: r.targetId, url: info.url || r.url || '', title: info.title || r.title || '' };"
    )


def _snapshot_body(collect_expr):
    return (
        "  const _isInternal = (u) => {\n"
        "    if (!u) return false;\n"
        "    if (u.indexOf('chrome://') === 0 || u.indexOf('edge://') === 0\n"
        "        || u.indexOf('devtools://') === 0 || u.indexOf('chrome-extension://') === 0) return true;\n"
        "    if (u.indexOf('about:') === 0 && u !== 'about:blank') return true;\n"
        "    return false;\n"
        "  };\n"
        "  const tabs = await listTabs();\n"
        "  const out = [];\n"
        "  for (const t of tabs) {\n"
        "    if (_isInternal(t.url || '')) continue;\n"
        "    let closed = false;\n"
        "    try { await switchTab(t.targetId); } catch (e) { closed = true; }\n"
        "    if (closed) continue;\n"
        "    let info = {};\n"
        "    try { info = await pageInfo(); } catch (e) {}\n"
        "    if (info && info.dialog) {\n"
        "      try { await cdp('Page.handleJavaScriptDialog', { accept: true }); } catch (e) {}\n"
        "      try { info = await pageInfo(); } catch (e) {}\n"
        "    }\n"
        "    // 导航中的 tab js() 会抛(在 .catch 里数据为 null); 已加载但 SPA 未水合时\n"
        "    // meta 为空(布局未落定 → 元素矩形全为 0)。两种情况都重试一次并等 1s,\n"
        "    // 避免快照跑在页面空壳上(等价 chrome observe 的 wait_for_timeout 语义)。\n"
        "    let data = null;\n"
        "    for (let attempt = 0; attempt < 2; attempt++) {\n"
        "      try { data = await js(" + json.dumps(collect_expr) + "); } catch (e) { data = null; }\n"
        "      if (data && Array.isArray(data.meta) && data.meta.length > 0) break;\n"
        "      if (attempt === 0) { try { await wait(1); } catch (e) {} }\n"
        "    }\n"
        "    out.push({\n"
        "      targetId: t.targetId,\n"
        "      url: (data && data.url) || info.url || t.url || '',\n"
        "      title: (data && data.title) || info.title || t.title || '',\n"
        "      data: data,\n"
        "    });\n"
        "  }\n"
        "  RESULT = out;"
    )


def _close_body(task_space_name):
    return (
        "  await completeTaskSpace(" + json.dumps(task_space_name) + ", { keep: false });\n"
        "  RESULT = { ok: true };"
    )


class EgoFrame:
    """最小 frame 代理: 只暴露 hitl 用到的 .evaluate(转发到所在页面的 tab)。"""

    def __init__(self, page):
        self._page = page

    async def evaluate(self, expr):
        return await self._page.evaluate(expr)


class _EgoKeyboard:
    def __init__(self, page):
        self._page = page

    async def press(self, key):
        return await self._page._press_key(key)


class EgoPage:
    """鸭子类型模拟 Playwright Page 被用到的子集。

    - url / is_closed(): 纯缓存同步读取(hitl 同步调用), 由每次异步操作顺带刷新;
    - evaluate(fn, arg=None): fn 是 JS 字符串; 有 arg 时内联成 `(fn)(arg)` 交给 js();
    - goto: 原地导航用 gotoUrl(不用 openOrReuseTab, 否则会开新 tab 漂移 currentTab);
    - frames / main_frame: 单主 frame 代理(跨域 iframe 不注入, hitl 捕获静默失败);
    - wait_for_load_state / wait_for_timeout: no-op(snapshot/导航已处理等待)。
    """

    def __init__(self, browser, target_id, url="", title=""):
        self._browser = browser
        self.target_id = target_id
        self.url = url
        self._title = title
        self._closed = False
        self._last_data = None
        self._main_frame = EgoFrame(self)
        self.keyboard = _EgoKeyboard(self)

    def __repr__(self):
        return f"<EgoPage {self.target_id} {self.url}>"

    @property
    def main_frame(self):
        return self._main_frame

    @property
    def frames(self):
        return [self._main_frame]

    def is_closed(self):
        return self._closed

    def on(self, *a, **kw):
        return self  # no-op: ego 不注入 dialog/页面监听(由快照内 cdp 处理 dialog)

    async def wait_for_load_state(self, *a, **kw):
        pass  # no-op

    async def wait_for_timeout(self, *a, **kw):
        pass  # no-op

    async def evaluate(self, fn, arg=None):
        if arg is None:
            expr = fn
        else:
            expr = f"({fn})({json.dumps(arg)})"
        return await self._browser._eval_in_page(self, expr)

    async def goto(self, url, wait_until=None, timeout=None):
        opts = {}
        if timeout:
            opts["timeout"] = max(1, int(timeout / 1000))  # 毫秒 → 秒
        return await self._browser._goto_in_page(self, url, opts)

    async def close(self):
        return await self._browser._close_in_page(self)

    async def _press_key(self, key):
        return await self._browser._press_key_in_page(self, key)


class EgoBrowser:
    backend = "ego_lite"

    def __init__(self, task_space="hisbuddy", timeout=180):
        self.task_space_name = task_space
        self._timeout = timeout
        self.headless = False      # ego 始终有窗口; 避免 hitl 误报 headless
        self.context = None        # 兜住意外访问(browser.context 仅 chrome 用)
        self.launched_via = None
        self.pages = []            # 稳定的 EgoPage 对象(按 targetId 复用, 增删才变化)
        self.page = None           # 固定主 tab
        self._pages_by_id = {}

    async def start(self):
        result = await self._run(_start_body())
        if not isinstance(result, list):
            raise RuntimeError(f"listTabs 返回异常: {result!r}")
        rows = []
        for t in result:
            if _is_internal_url(t.get("url", "")):
                continue
            rows.append({"targetId": t["targetId"], "url": t.get("url", ""),
                         "title": t.get("title", ""), "data": None})
        self._reconcile(rows)
        if self.page is None:
            opened = await self._run(_open_blank_body())
            if not isinstance(opened, dict) or opened.get("__error"):
                raise RuntimeError(f"任务空间无可用 tab 且无法新建: {opened!r}")
            self._reconcile([{"targetId": opened["targetId"],
                              "url": opened.get("url", ""),
                              "title": opened.get("title", ""), "data": None}])
        self.launched_via = f"ego_lite task_space={self.task_space_name}"
        return self.page

    async def snapshot_all(self):
        """一个 heredoc 收集所有非内部 tab 的快照, 返回 (page_map, all_data)。

        all_data 元素是 (EgoPage, data, None) 三元组(与 chrome 对齐, handle 位为 None)。
        page_map 按 chrome 语义: 全局元素编号 → 页面(供 _pick_primary 等使用)。
        """
        result = await self._run(_snapshot_body(_COLLECT_EXPR))
        if not isinstance(result, list):
            result = []
        self._reconcile(result)
        page_map, all_data = {}, []
        for p in self.pages:
            if p._closed:
                continue
            data = p._last_data or {}
            for _ in range(len(data.get("meta", []))):
                page_map[len(page_map)] = p
            all_data.append((p, data, None))
        return page_map, all_data

    def _reconcile(self, rows):
        """按 targetId 把 rows 合并进稳定的 pages 列表; 移除的页标记 closed。"""
        alive = {r["targetId"] for r in rows}
        for pid in list(self._pages_by_id):
            if pid not in alive:
                p = self._pages_by_id.pop(pid)
                p._closed = True
                if p in self.pages:
                    self.pages.remove(p)
        for r in rows:
            p = self._pages_by_id.get(r["targetId"])
            if p is None:
                p = EgoPage(self, r["targetId"], url=r.get("url", ""), title=r.get("title", ""))
                self._pages_by_id[r["targetId"]] = p
                self.pages.append(p)
            p._closed = False
            p.url = r.get("url") or p.url
            p._title = r.get("title") or p._title
            p._last_data = r.get("data")
        if self.page is None or self.page._closed or self.page not in self.pages:
            self.page = next((p for p in self.pages if not p._closed), None)

    async def close(self):
        try:
            await self._run(_close_body(self.task_space_name))
        except Exception:  # noqa: BLE001
            pass

    # ---- 子进程协议 ----

    async def _run(self, body):
        """执行一段 Node 脚本 body(顶层 await 语句, 以 RESULT = 值 结尾)。"""
        script = (
            "const task = await useOrCreateTaskSpace(" + json.dumps(self.task_space_name) + ");\n"
            "let RESULT = null;\n"
            "try {\n"
            + body + "\n"
            "} catch (e) {\n"
            "  RESULT = { __error: String((e && e.stack) || e) };\n"
            "}\n"
            "cliLog(JSON.stringify(RESULT));"
        )
        proc = await asyncio.create_subprocess_exec(
            "ego-browser", "nodejs",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(script.encode("utf-8")), timeout=self._timeout
            )
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError("ego-browser 子进程超时")
        stdout = stdout_b.decode("utf-8", "replace")
        stderr = stderr_b.decode("utf-8", "replace")
        result = _extract_json(stderr, stdout)
        if result is None:
            raise RuntimeError(
                "ego-browser 无有效输出:\n[stderr]\n" + stderr[-2000:] + "\n[stdout]\n" + stdout[-1000:]
            )
        if isinstance(result, dict) and result.get("__error"):
            raise RuntimeError(f"ego-browser 脚本错误: {result['__error']}")
        return result

    async def _eval_in_page(self, page, expr):
        body = (
            "  let closed = false;\n"
            "  try { await switchTab(" + json.dumps(page.target_id) + "); } catch (e) { closed = true; }\n"
            "  let info = {};\n"
            "  let result = null;\n"
            "  if (!closed) {\n"
            "    try { info = await pageInfo(); } catch (e) {}\n"
            "    if (info && info.dialog) {\n"
            "      try { await cdp('Page.handleJavaScriptDialog', { accept: true }); } catch (e) {}\n"
            "      try { info = await pageInfo(); } catch (e) {}\n"
            "    }\n"
            "    try { result = await js(" + json.dumps(expr) + "); } catch (e) { result = null; }\n"
            "  }\n"
            "  RESULT = { ok: !closed, result: result, url: info.url || '', title: info.title || '' };"
        )
        out = await self._run(body)
        page.url = out.get("url") or page.url
        if out.get("title"):
            page._title = out["title"]
        if not out.get("ok"):
            page._closed = True
        return out.get("result")

    async def _goto_in_page(self, page, url, opts):
        body = (
            "  let closed = false;\n"
            "  try { await switchTab(" + json.dumps(page.target_id) + "); } catch (e) { closed = true; }\n"
            "  let info = {};\n"
            "  let ok = false;\n"
            "  let err = null;\n"
            "  if (!closed) {\n"
            "    try { await gotoUrl(" + json.dumps(url) + ", " + json.dumps(opts) + "); ok = true; }\n"
            "    catch (e) { err = String(e); }\n"
            "  }\n"
            "  if (ok) { try { info = await pageInfo(); } catch (e) {} }\n"
            "  RESULT = { ok: ok, error: err, url: info.url || '', title: info.title || '' };"
        )
        out = await self._run(body)
        if not out.get("ok"):
            raise RuntimeError(f"ego goto 失败: {out.get('error')}")
        page.url = out.get("url") or page.url
        if out.get("title"):
            page._title = out["title"]
        return page

    async def _press_key_in_page(self, page, key):
        body = (
            "  let closed = false;\n"
            "  try { await switchTab(" + json.dumps(page.target_id) + "); } catch (e) { closed = true; }\n"
            "  if (!closed) { try { await pressKey(" + json.dumps(key) + "); } catch (e) {} }\n"
            "  RESULT = { ok: !closed };"
        )
        out = await self._run(body)
        if not out.get("ok"):
            raise RuntimeError("ego pressKey 失败: 目标 tab 已关闭")
        return True

    async def _close_in_page(self, page):
        body = (
            "  let closed = false;\n"
            "  try { await switchTab(" + json.dumps(page.target_id) + "); } catch (e) { closed = true; }\n"
            "  if (!closed) { try { await closeTab(); } catch (e) {} }\n"
            "  RESULT = { ok: !closed };"
        )
        out = await self._run(body)
        page._closed = True
        return out.get("ok")
