"""人工介入(HITL): 注入页面监听 JS, 录制人工在浏览器里的操作, 完成后交还 Agent。

人工介入期间 agent 暂停 LLM 循环, 只做两件事:
1. 在页面右上角注入浮层面板(问题 + 可选提示 + "完成"按钮);
2. 轮询采集 `window.__agent_rec__.events` 里的语义步骤(点击/输入/选择/回车/跳转),
   直到人工点击完成按钮 / 按 Ctrl+Shift+Enter / 终端输入 continue。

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
  window.__agent_rec__ = { events: [], done: false, note: '' };

  const TAGLIST = 'a,button,input,select,textarea,[role="button"],[role="link"],[contenteditable="true"],[onclick],[tabindex]';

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
    return !!el && el.nodeType === 1 && !(el.closest && el.closest('#__agent_hitl_panel__'));
  }
  function sameKey(a, b) {
    return a.tag === b.tag && a.attrs.id === b.attrs.id && a.attrs.name === b.attrs.name &&
           a.attrs.placeholder === b.attrs.placeholder;
  }

  document.addEventListener('click', (e) => {
    if (window.__agent_rec__.done) return;
    const el = e.target && e.target.closest ? e.target.closest(TAGLIST) : null;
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

# 面板 JS: question 通过 __QUESTION__ 占位符用 .replace 嵌入(避免 str.format 与 JS 花括号冲突)。
# 点击完成按钮或按 Ctrl+Shift+Enter 置 done=true 并读取 note。
PANEL_JS = """(() => {
  const question = __QUESTION__;
  const esc = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const old = document.getElementById('__agent_hitl_panel__');
  if (old) old.remove();
  const p = document.createElement('div');
  p.id = '__agent_hitl_panel__';
  p.style.cssText = 'position:fixed;top:10px;right:10px;z-index:2147483647;background:#fff8e1;' +
    'border:2px solid #f57c00;padding:10px 14px;font:13px/1.5 -apple-system,Segoe UI,sans-serif;' +
    'color:#222;max-width:360px;box-shadow:0 4px 16px rgba(0,0,0,.35);border-radius:8px;';
  p.innerHTML =
    '<div style="font-weight:700;">🤚 Agent 请求人工介入</div>' +
    '<div style="margin:6px 0;word-break:break-word;">' + esc(question) + '</div>' +
    '<textarea id="__agent_note__" rows="2" style="width:100%;box-sizing:border-box;margin:4px 0;font:12px sans-serif;" placeholder="可选: 给 Agent 的提示(比如: 接下来提交表单)"></textarea>' +
    '<button id="__agent_done_btn__" style="width:100%;padding:8px;font-size:14px;font-weight:600;background:#2e7d32;color:#fff;border:0;border-radius:6px;cursor:pointer;">✅ 操作完成, 交给 Agent 继续 (或 Ctrl+Shift+Enter)</button>';
  document.documentElement.appendChild(p);
  document.getElementById('__agent_done_btn__').addEventListener('click', () => {
    window.__agent_rec__.done = true;
    window.__agent_rec__.note = (document.getElementById('__agent_note__') || {}).value || '';
  });
  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.shiftKey && e.key === 'Enter') window.__agent_rec__.done = true;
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
        """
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
        try:
            await page.evaluate(self._panel_js(question))
        except Exception:  # noqa: BLE001
            pass

    async def run(self, question):
        """请求人工介入。阻塞直到人工完成, 返回 (steps, note)。"""
        if self.browser.headless:
            print("⚠️ headless 模式下人工无法直接操作浏览器, 将只能通过终端交互。", flush=True)
        print("\n" + "=" * 60, flush=True)
        print(f"🤚 Agent 请求人工介入: {question}", flush=True)
        print("请在浏览器里直接操作; 完成后点击右上角按钮 / 按 Ctrl+Shift+Enter / 终端输入 continue 回车。", flush=True)
        print("=" * 60, flush=True)

        page = self.browser.page
        await self._ensure(page, question, need_panel=True)

        steps, note = [], ""
        last_url = ""
        try:
            last_url = page.url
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
            try:
                await self._ensure(page, question, need_panel=False)
                raw = await page.evaluate("window.__agent_rec__.events")
                done = await page.evaluate("window.__agent_rec__.done")
                note = await page.evaluate("window.__agent_rec__.note")
            except Exception:  # noqa: BLE001 页面正在跳转/销毁
                raw, done = [], False
            if raw:
                try:
                    await page.evaluate("window.__agent_rec__.events.length = 0")
                except Exception:  # noqa: BLE001
                    pass
                steps.extend(raw)

            try:
                cur = page.url
            except Exception:  # noqa: BLE001
                cur = last_url
            if cur != last_url:
                steps.append({"action": "navigate", "url": cur})
                last_url = cur

            if done or term_done.get("done"):
                break
            await asyncio.sleep(0.25)

        # 清理面板, 避免混入后续快照
        try:
            await page.evaluate("document.getElementById('__agent_hitl_panel__') && document.getElementById('__agent_hitl_panel__').remove()")
        except Exception:  # noqa: BLE001
            pass

        steps = merge_steps(steps)
        if steps:
            print(f"📝 已录制人工操作 {len(steps)} 步:", flush=True)
            print(format_steps(steps), flush=True)
        return steps, note
