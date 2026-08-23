"""人工介入(HITL): 注入页面监听 JS, 录制人工在浏览器里的操作, 完成后交还 Agent。

人工介入期间 agent 暂停 LLM 循环, 只做两件事:
1. 在页面顶部注入一条轻量接管状态条(提示 + 实时操作计数 + "退出接管"按钮),
   不阻断页面交互, 用户直接在网页上正常操作;
2. 轮询采集 `window.__agent_rec__.events` 里的语义步骤(点击/输入/选择/回车/跳转),
   直到人工点击退出按钮 / 按 Ctrl+Shift+Enter / 终端输入 continue。

步骤统一为语义格式(与 agent 动作共用), 便于 memory 落盘与 replay 回放:
  {"action": "click",  "target": {tag, attrs, text}}
  {"action": "type",   "target": {...}, "value": "..."}
  {"action": "select", "target": {...}, "value": "选项文本"}
  {"action": "enter",  "target": {...}}
  {"action": "navigate", "url": "..."}
"""

import asyncio
import json
import threading

# 录制 JS: 幂等注入, 捕获人工的 click / input / change / Enter。
# 目标元素转成语义 descriptor(与 browser.py 的 COLLECT_JS meta 同构)。
# 导航后 window 销毁, 轮询检测到未安装会重新注入(见 run())。
RECORDER_JS = r"""(() => {
  if (window.__agent_rec_installed__) return;
  window.__agent_rec_installed__ = true;
  window.__agent_rec__ = { events: [], done: false, note: '', accumulated: 0 };

  // 可交互判断与 browser.py 的 COLLECT_JS 同源(强信号 + cursor:pointer 弱信号),
  // 保证人工点击 div/li 等自定义选项也能被录成语义步骤。
  const INTERACTIVE_TAGS = new Set(['a','button','input','select','textarea','summary','label','li']);
  const INTERACTIVE_ROLES = new Set(['button','link','option','checkbox','radio','menuitem','menuitemcheckbox','menuitemradio','tab','switch','combobox','textbox','searchbox','listbox','slider','spinbutton','treeitem','gridcell']);
  const INLINE_EVENTS = ['onclick','onmousedown','onmouseup','onkeydown','onkeypress','oninput','onchange','onfocus','ontouchstart'];
  // 强信号与 browser.py 的 COLLECT_JS 同源: 内建标签/role/内联事件/tabindex/contenteditable。
  // 弱信号(仅 cursor:pointer)单独走 isInteractive 里。
  const BARE_TAGS = new Set(['img','svg','canvas','video','audio','iframe','br','hr','embed','object','picture','source']);
  function isStrong(el) {
    if (INTERACTIVE_TAGS.has(el.tagName.toLowerCase())) return true;
    const role = (el.getAttribute('role') || '').toLowerCase();
    if (INTERACTIVE_ROLES.has(role)) return true;
    for (const ev of INLINE_EVENTS) if (el.hasAttribute(ev)) return true;
    const ti = el.getAttribute('tabindex');
    if (ti !== null && parseInt(ti, 10) >= 0) return true;
    if (el.isContentEditable) return true;
    return false;
  }
  function isInteractive(el) {
    if (!el || el.nodeType !== 1) return false;
    if (isStrong(el)) return true;
    try {
      const cur = getComputedStyle(el).cursor;
      return cur === 'pointer' || cur === 'hand';
    } catch (e) { return false; }
  }
  function nearestInteractive(target) {
    // 点击点优先归到强信号/带文本的交互祖先(如选项 div.option>img 归到 div),
    // 而不是被纯装饰性的弱信号叶子(图标 img)截胡 → 录成空 <img> 无文本目标。
    let el = target;
    let bare = null; // 仅靠 cursor 命中的装饰性叶子, 作兜底
    while (el && el.nodeType === 1) {
      if (isInteractive(el)) {
        if (isStrong(el) || !BARE_TAGS.has(el.tagName.toLowerCase())) return el;
        if (!bare) bare = el;
      }
      el = el.parentElement;
    }
    return bare;
  }

  function descOf(el) {
    if (!el || el.nodeType !== 1) return null;
    const tag = el.tagName.toLowerCase();
    const attrs = {};
    for (const k of ['id','name','type','placeholder','href','aria-label','title','role']) {
      const v = el.getAttribute(k);
      if (v && v.trim()) attrs[k] = v.trim().slice(0, 80);
    }
    const text = (el.innerText || el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 120);
    return { tag, attrs, text };
  }
  function valid(el) {
    if (!el || el.nodeType !== 1) return false;
    // 排除 HITL 状态条本身的操作
    if (el.closest && el.closest('#__agent_hitl_panel__')) return false;
    return true;
  }
  function sameKey(a, b) {
    return a.tag === b.tag && a.attrs.id === b.attrs.id && a.attrs.name === b.attrs.name &&
           a.attrs.placeholder === b.attrs.placeholder;
  }

  document.addEventListener('click', (e) => {
    if (window.__agent_rec__.done) return;
    const el = nearestInteractive(e.target);
    if (!valid(el)) return;
    const d = descOf(el);
    if (d) window.__agent_rec__.events.push({ action: 'click', target: d });
  }, true);

  document.addEventListener('input', (e) => {
    if (window.__agent_rec__.done) return;
    const el = e.target;
    if (!valid(el) || el.tagName === 'SELECT') return;
    const d = descOf(el);
    if (!d) return;
    let v = '';
    if (el.isContentEditable) v = el.innerText || '';
    else if (el.value !== undefined) v = el.value;
    d.value = String(v).slice(0, 500);
    const ev = window.__agent_rec__.events;
    const last = ev[ev.length - 1];
    if (last && last.action === 'type' && sameKey(last.target, d)) {
      last.value = d.value;  // 连续输入只合并更新值, 不新增事件
    } else {
      ev.push({ action: 'type', target: d, value: d.value });
    }
  }, true);

  document.addEventListener('change', (e) => {
    if (window.__agent_rec__.done) return;
    const el = e.target;
    if (!valid(el) || el.tagName !== 'SELECT') return;
    const d = descOf(el);
    if (!d) return;
    const opt = el.options[el.selectedIndex];
    const val = opt ? (opt.textContent || '').trim() : null;
    window.__agent_rec__.events.push({ action: 'select', target: d, value: val });
  }, true);

  document.addEventListener('keydown', (e) => {
    if (window.__agent_rec__.done) return;
    if (e.key === 'Enter' && valid(e.target) &&
        (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.isContentEditable)) {
      const d = descOf(e.target);
      if (d) window.__agent_rec__.events.push({ action: 'enter', target: d });
    }
  }, true);
})()"""

# 接管状态条 JS: 页面顶部固定横幅, 显示接管提示 + 实时操作计数 + 退出按钮。
# 不阻断页面操作, 用户直接在页面上正常操作即可。
# question 通过 __QUESTION__ 占位符用 .replace 嵌入(避免 str.format 与 JS 花括号冲突)。
PANEL_JS = """(() => {
  const question = __QUESTION__;
  const esc = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const old = document.getElementById('__agent_hitl_panel__');
  if (old) old.remove();

  const bar = document.createElement('div');
  bar.id = '__agent_hitl_panel__';
  bar.style.cssText = 'position:fixed;top:0;left:0;right:0;z-index:2147483647;' +
    'background:linear-gradient(135deg,#1a237e,#283593);color:#fff;' +
    'font:13px/1.5 -apple-system,Segoe UI,sans-serif;' +
    'padding:8px 16px;display:flex;align-items:center;gap:12px;' +
    'box-shadow:0 2px 12px rgba(0,0,0,.3);user-select:none;';

  const badge = document.createElement('span');
  badge.style.cssText = 'background:#ff6f00;color:#fff;padding:2px 8px;border-radius:10px;' +
    'font-size:11px;font-weight:700;white-space:nowrap;';
  badge.textContent = '人工接管';

  const info = document.createElement('span');
  info.style.cssText = 'flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;';
  info.innerHTML = '<b>Agent 请求协助:</b> ' + esc(question);

  const counter = document.createElement('span');
  counter.id = '__agent_hitl_counter__';
  counter.style.cssText = 'background:rgba(255,255,255,.15);padding:2px 10px;border-radius:10px;' +
    'font-size:12px;white-space:nowrap;';
  counter.textContent = '已录制 0 步';

  const note = document.createElement('input');
  note.id = '__agent_note__';
  note.type = 'text';
  note.placeholder = '给 Agent 的提示(可选)';
  note.style.cssText = 'background:rgba(255,255,255,.92);color:#1a237e;border:0;border-radius:6px;' +
    'padding:6px 10px;font-size:12px;flex:0 1 220px;min-width:120px;';
  note.addEventListener('input', () => {
    if (window.__agent_rec__) window.__agent_rec__.note = note.value;
  });

  const exitBtn = document.createElement('button');
  exitBtn.id = '__agent_done_btn__';
  exitBtn.style.cssText = 'background:#43a047;color:#fff;border:0;border-radius:6px;' +
    'padding:6px 16px;font-size:13px;font-weight:600;cursor:pointer;white-space:nowrap;' +
    'transition:background .2s;';
  exitBtn.textContent = '退出接管';
  exitBtn.onmouseover = () => exitBtn.style.background = '#2e7d32';
  exitBtn.onmouseout = () => exitBtn.style.background = '#43a047';

  bar.appendChild(badge);
  bar.appendChild(info);
  bar.appendChild(counter);
  bar.appendChild(note);
  bar.appendChild(exitBtn);
  document.documentElement.appendChild(bar);

  // 实时更新操作计数(accumulated 是已 drain 到 Python 的历史步数, events.length 是当前页面待采集的步数)
  setInterval(() => {
    const rec = window.__agent_rec__;
    const n = rec ? (rec.accumulated || 0) + (rec.events ? rec.events.length : 0) : 0;
    counter.textContent = '已录制 ' + n + ' 步';
  }, 500);

  exitBtn.addEventListener('click', () => {
    window.__agent_rec__.done = true;
    bar.style.background = '#37474f';
    exitBtn.textContent = '已退出';
    exitBtn.disabled = true;
  });

  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.shiftKey && e.key === 'Enter') {
      window.__agent_rec__.done = true;
    }
  }, true);
})()"""

def _same_target(a, b):
    if not a or not b:
        return False
    return (a.get("tag") == b.get("tag")
            and (a.get("attrs") or {}).get("id") == (b.get("attrs") or {}).get("id")
            and (a.get("attrs") or {}).get("name") == (b.get("attrs") or {}).get("name")
            and (a.get("attrs") or {}).get("placeholder") == (b.get("attrs") or {}).get("placeholder"))


def merge_steps(steps):
    """合并连续同目标的 type 事件、去重相邻 navigate。"""
    out = []
    for s in steps:
        if s.get("action") == "type":
            if out and out[-1].get("action") == "type" and _same_target(out[-1].get("target"), s.get("target")):
                out[-1]["value"] = s.get("value", "")
                continue
        if s.get("action") == "navigate":
            if out and out[-1].get("action") == "navigate" and out[-1].get("url") == s.get("url"):
                continue
        out.append(s)
    return out


def format_steps(steps):
    """语义步骤 → 中文文本(给 LLM / 终端看)。"""
    lines = []
    for s in steps:
        t = s.get("target") or {}
        label = (t.get("text") or (t.get("attrs") or {}).get("placeholder")
                 or (t.get("attrs") or {}).get("name") or t.get("tag") or "")
        act = s.get("action")
        if act == "click":
            lines.append(f"  点击: {label}")
        elif act == "type":
            lines.append(f"  输入: {label} = {s.get('value', '')}")
        elif act == "select":
            lines.append(f"  选择下拉: {label} = {s.get('value', '')}")
        elif act == "enter":
            lines.append(f"  按回车: {label}")
        elif act == "navigate":
            lines.append(f"  跳转: {s.get('url', '')}")
        elif act == "note":
            lines.append(f"  [提示] {s.get('text', '')}")
    return "\n".join(lines)


class HumanInTheLoop:
    def __init__(self, browser, terminal_fallback=True):
        self.browser = browser
        self.terminal_fallback = terminal_fallback

    def _panel_js(self, question):
        return PANEL_JS.replace("__QUESTION__", json.dumps(question, ensure_ascii=False))

    async def _ensure(self, page, question, need_panel):
        """确保页面已安装录制 JS(幂等); need_panel 时(首次或导航后新文档)再补装面板。

        面板仅在必要时刻重装, 避免每次轮询清掉人工正在输入的提示。
        同时尝试注入所有 iframe(跨域 iframe 会静默失败)。
        注入面板后会验证是否成功, 失败则等待页面加载完成后重试。
        """
        # 先等待页面达到可交互状态, 避免注入失败
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:  # noqa: BLE001
            pass

        try:
            installed = await page.evaluate("window.__agent_rec_installed__ === true")
        except Exception:  # noqa: BLE001 页面正在跳转
            return
        if installed and not need_panel:
            return
        if not installed:
            try:
                await page.evaluate(RECORDER_JS)
            except Exception:  # noqa: BLE001
                return
        # 尝试注入所有 iframe
        for frame in page.frames:
            if frame != page.main_frame:
                try:
                    await frame.evaluate(RECORDER_JS)
                except Exception:  # noqa: BLE001 跨域 iframe 静默失败
                    pass
        if need_panel:
            # 注入面板
            try:
                await page.evaluate(self._panel_js(question))
            except Exception:  # noqa: BLE001
                pass
            # 验证面板是否注入成功, 失败则等待后重试
            try:
                panel_exists = await page.evaluate(
                    "!!document.getElementById('__agent_hitl_panel__')"
                )
                if not panel_exists:
                    await asyncio.sleep(0.5)
                    await page.evaluate(self._panel_js(question))
            except Exception:  # noqa: BLE001
                pass

    async def run(self, question):
        """请求人工介入。阻塞直到人工完成, 返回 (steps, note)。
        支持多页面(主页面+弹窗/子页面)和 iframe 的录制。
        """
        if self.browser.headless:
            print("⚠️ headless 模式下人工无法直接操作浏览器, 将只能通过终端交互。", flush=True)
        print("\n" + "=" * 60, flush=True)
        print(f"🤚 Agent 请求人工介入: {question}", flush=True)
        print("页面顶部已显示接管状态条, 请直接在浏览器里正常操作(包括子页面)。", flush=True)
        print("操作完成后点击 [退出接管] 按钮 / 按 Ctrl+Shift+Enter / 终端输入 continue 回车。", flush=True)
        print("=" * 60, flush=True)

        # 初始注入所有页面
        for p in list(self.browser.pages):
            await self._ensure(p, question, need_panel=True)

        steps, note = [], ""
        page_urls = {}  # 跟踪每个页面的 URL, 检测导航
        for p in list(self.browser.pages):
            try:
                page_urls[id(p)] = p.url
            except Exception:  # noqa: BLE001
                pass

        term_done = {}
        if self.terminal_fallback:
            def _wait_term():
                try:
                    val = input(">>> [人工] 操作完成后, 在终端输入 continue 并回车: ")
                    term_done["done"] = val.strip().lower() in ("continue", "c", "继续", "")
                except Exception:  # noqa: BLE001
                    pass
            threading.Thread(target=_wait_term, daemon=True).start()

        while True:
            # 遍历所有页面(包括新打开的弹窗/子页面)
            all_pages = list(self.browser.pages)
            for p in all_pages:
                if p.is_closed():
                    continue

                # 检测新页面: 如果不在已跟踪列表中, 注入录制 JS 和面板
                if id(p) not in page_urls:
                    await self._ensure(p, question, need_panel=True)
                    try:
                        await p.evaluate(f"window.__agent_rec__.accumulated = {len(steps)}")
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        page_urls[id(p)] = p.url
                    except Exception:  # noqa: BLE001
                        pass

                # 检测导航: 如果 URL 变化, 重新注入面板
                try:
                    cur_url = p.url
                except Exception:  # noqa: BLE001
                    continue
                if page_urls.get(id(p)) != cur_url:
                    await self._ensure(p, question, need_panel=True)
                    try:
                        await p.evaluate(f"window.__agent_rec__.accumulated = {len(steps)}")
                    except Exception:  # noqa: BLE001
                        pass
                    steps.append({"action": "navigate", "url": cur_url})
                    page_urls[id(p)] = cur_url
                else:
                    await self._ensure(p, question, need_panel=False)

                # 从主页面的所有 frame 收集事件
                for frame in [p.main_frame] + [f for f in p.frames if f != p.main_frame]:
                    try:
                        raw = await frame.evaluate("window.__agent_rec__ ? window.__agent_rec__.events : []")
                        if raw:
                            await frame.evaluate("window.__agent_rec__.events.length = 0")
                            steps.extend(raw)
                    except Exception:  # noqa: BLE001 跨域 frame 或 frame 已销毁
                        pass

                # 更新所有页面的 accumulated, 让计数器显示全局步数
                try:
                    await p.evaluate(f"window.__agent_rec__.accumulated = {len(steps)}")
                except Exception:  # noqa: BLE001
                    pass

            # 检查是否完成(任一页面的 done 标记)
            done = False
            for p in all_pages:
                if p.is_closed():
                    continue
                try:
                    if await p.evaluate("window.__agent_rec__ && window.__agent_rec__.done"):
                        done = True
                        break
                except Exception:  # noqa: BLE001
                    pass
            if done or term_done.get("done"):
                break
            await asyncio.sleep(1)

        # 读取人工填写的提示(任一页面非空即采用)
        for p in list(self.browser.pages):
            if p.is_closed():
                continue
            try:
                n = await p.evaluate("window.__agent_rec__ ? (window.__agent_rec__.note || '') : ''")
                if n:
                    note = n
            except Exception:  # noqa: BLE001
                pass

        # 清理所有页面的面板, 避免混入后续快照
        for p in list(self.browser.pages):
            if p.is_closed():
                continue
            try:
                await p.evaluate("""(() => {
                    const panel = document.getElementById('__agent_hitl_panel__');
                    if (panel) panel.remove();
                })()""")
            except Exception:  # noqa: BLE001
                pass

        steps = merge_steps(steps)
        if steps:
            print(f"📝 已录制人工操作 {len(steps)} 步:", flush=True)
            print(format_steps(steps), flush=True)
        return steps, note
