"""浏览器封装：Playwright 启动（带 channel=chrome 兜底）+ 页面元素收集 JS。

页面状态策略（本机 DeepSeek 是纯文本模型，无视觉）：
不用截图，用一段 JS 把页面可交互元素提取成带编号的文本快照，喂给 LLM 决策。
"""

import asyncio

from playwright.async_api import async_playwright

# 收集可交互元素 + 元信息。
# 返回 { els: [Element], meta: [...], url, title, text }：
#   els  真实 DOM 元素数组，动作 JS 按 index 定位用（handle 持有，不序列化到 Python）；
#   meta 纯对象元信息，用于渲染给 LLM。
COLLECT_JS = r"""() => {
  const TAGS = [
    'a', 'button', 'input', 'select', 'textarea', 'summary', 'label',
    '[role="button"]', '[role="link"]', '[role="option"]', '[role="checkbox"]',
    '[onclick]', '[contenteditable="true"]', '[tabindex]'
  ].join(', ');
  const els = [...document.querySelectorAll(TAGS)].filter(el => {
    if (el.closest && el.closest('#__agent_hitl_panel__')) return false; // 人工介入面板不混入快照
    const r = el.getBoundingClientRect();
    if (r.width < 5 || r.height < 5) return false;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') return false;
    if (el.disabled) return false;
    return true;
  });
  const meta = els.map(el => {
    const tag = el.tagName.toLowerCase();
    const attrs = {};
    for (const k of ['id', 'name', 'type', 'placeholder', 'href', 'aria-label', 'title', 'role']) {
      const v = el.getAttribute(k);
      if (v && v.trim()) attrs[k] = v.trim().slice(0, 80);
    }
    // 输入框当前值（密码框不暴露）
    if (el instanceof HTMLInputElement && el.type !== 'password') {
      const v = el.value;
      if (v && String(v).trim()) attrs.value = String(v).slice(0, 80);
    }
    const text = (el.innerText || el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 120);
    return { tag, attrs, text };
  });
  return {
    els: els,
    meta: meta,
    url: location.href,
    title: document.title,
    text: (document.body ? document.body.innerText : '').replace(/\n{3,}/g, '\n\n').slice(0, 8000),
  };
}"""


def render_observation(data, max_elements=60):
    """把快照渲染成给 LLM 看的文本。

    data 可以是:
    - dict:        单页面数据(向后兼容)
    - list of (label, data): 多页面数据, 自动加分隔标题
    """
    if isinstance(data, list):
        if len(data) == 1:
            return render_observation(data[0][1], max_elements)
        parts = []
        gi = 0
        for label, d in data:
            lines = [f"\n===== 页面: {label} =====",
                     f"Title: {d['title']}", "可交互元素:"]
            shown = 0
            for n in d["meta"]:
                if shown >= max_elements:
                    break
                attr = " ".join(f'{k}="{v}"' for k, v in n["attrs"].items())
                tag = f"<{n['tag']}" + (f' {attr}' if attr else "") + f">{n['text']}</{n['tag']}>"
                lines.append(f"[{gi}] {tag}")
                gi += 1
                shown += 1
            if len(d["meta"]) > shown:
                lines.append(f"...(该页共 {len(d['meta'])} 个元素, 仅显示前 {shown} 个)")
            lines.append("--- 页面可见文本(节选) ---")
            lines.append(d["text"])
            parts.append("\n".join(lines))
        return "\n".join(parts)

    lines = [f"URL: {data['url']}", f"Title: {data['title']}", "可交互元素:"]
    for i, n in enumerate(data["meta"][:max_elements]):
        attr = " ".join(f'{k}="{v}"' for k, v in n["attrs"].items())
        tag = f"<{n['tag']}" + (f' {attr}' if attr else "") + f">{n['text']}</{n['tag']}>"
        lines.append(f"[{i}] {tag}")
    if len(data["meta"]) > max_elements:
        lines.append(f"...(共 {len(data['meta'])} 个元素, 仅显示前 {max_elements} 个)")
    lines.append("--- 页面可见文本(节选) ---")
    lines.append(data["text"])
    return "\n".join(lines)


class Browser:
    def __init__(self, headless=True, login_state=None):
        self.headless = headless
        self.login_state = login_state  # storage_state 文件路径, 存在则加载, 用于复用登录态
        self.pw = None
        self.browser = None
        self.context = None
        self.page = None
        self.pages = []           # 跟踪所有打开的页面(主页面 + 弹窗/子页面)
        self.launched_via = None

    async def start(self):
        self.pw = await async_playwright().start()
        # 兜底顺序（本机实测: headless 默认走 chromium_headless_shell 常缺失, channel=chrome 用系统 Chrome 最稳）
        order = [{"channel": "chrome"}, {"channel": None}]
        if not self.headless:
            order = [{"channel": None}, {"channel": "chrome"}]
        last_err = None
        for cfg in order:
            opts = {"headless": self.headless}
            if cfg["channel"]:
                opts["channel"] = cfg["channel"]
            try:
                self.browser = await self.pw.chromium.launch(**opts)
                self.launched_via = f"chromium channel={cfg['channel'] or 'bundled'}"
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
        if self.browser is None:
            raise RuntimeError(f"浏览器启动失败(所有方案均失败): {last_err}")
        ctx_kwargs = {"storage_state": self.login_state} if self.login_state else {}
        self.context = await self.browser.new_context(**ctx_kwargs)
        self.page = await self.context.new_page()
        self.pages = [self.page]
        # 自动关闭 alert/confirm, 避免挂起
        self.page.on("dialog", lambda d: asyncio.create_task(d.dismiss()))
        # 监听新页面(弹窗/新标签页), 自动跟踪并注入录制 JS
        self.context.on("page", lambda p: asyncio.create_task(self._on_popup(p)))
        return self.page

    async def _on_popup(self, page):
        """处理新打开的弹窗/标签页: 跟踪、设置 dialog 处理、注入录制 JS。"""
        self.pages.append(page)
        page.on("dialog", lambda d: asyncio.create_task(d.dismiss()))
        page.on("close", lambda: self.pages.remove(page) if page in self.pages else None)
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=10000)
            from hitl import RECORDER_JS
            await page.evaluate(RECORDER_JS)
            print(f"📄 已跟踪新页面并注入录制: {page.url}", flush=True)
        except Exception:  # noqa: BLE001
            pass

    async def snapshot_handle(self, retries=3):
        """收集当前页面。返回 (handle, data)：
        handle 是 JSHandle, 持有页面元素数组, 供动作按 index 定位；
        data 是序列化后的元信息(meta/url/title/text), 供渲染。
        新建页面/导航刚结束时 evaluate_handle 偶发 "context destroyed" 竞态, 重试兜底。
        """
        for i in range(retries):
            try:
                handle = await self.page.evaluate_handle(COLLECT_JS)
                data = await handle.json_value()
                return handle, data
            except Exception:  # noqa: BLE001
                if i == retries - 1:
                    raise
                await asyncio.sleep(0.4)

    async def snapshot_all(self, retries=3):
        """收集所有打开的页面。返回 (page_map, all_data)：
        page_map: {index: page} 元素全局编号 → 所在 Page, 供动作路由;
        all_data: [(page, data, handle), ...] 每个页面的 Page 对象、快照数据和 JSHandle。
        已关闭的页面自动跳过。
        """
        page_map, all_data = {}, []
        for p in list(self.pages):
            if p.is_closed():
                self.pages.remove(p)
                continue
            for i in range(retries):
                try:
                    handle = await p.evaluate_handle(COLLECT_JS)
                    data = await handle.json_value()
                    for _ in range(len(data.get("meta", []))):
                        page_map[len(page_map)] = p
                    all_data.append((p, data, handle))
                    break
                except Exception:  # noqa: BLE001
                    if i == retries - 1:
                        break
                    await asyncio.sleep(0.4)
        return page_map, all_data

    async def close(self):
        if self.context:
            try:
                await self.context.close()
            except Exception:  # noqa: BLE001
                pass
        if self.browser:
            try:
                await self.browser.close()
            except Exception:  # noqa: BLE001
                pass
        if self.pw:
            try:
                await self.pw.stop()
            except Exception:  # noqa: BLE001
                pass
