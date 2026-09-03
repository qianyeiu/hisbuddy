"""Agent Loop: 观察 → 思考(LLM) → 行动(工具) → 再观察。

LLM 只负责决策(选工具和参数), Playwright 通过 ToolRunner 执行。
每次迭代把最新快照追加进上下文, 让模型基于真实页面状态行动。

记忆 = 四类记忆(见 memory.py), 不再回放旧动作:
- 任务中采集访问的页面/agent 动作/人工介入步骤(note), 任务结束用一次 LLM 调用
  抽取四类记忆(web_page/user_pref/task_pattern/failure_lesson), 写入 milvus-lite;
- 新请求进来先做 embedding 语义检索 + URL 精确匹配 + 时间衰减 → topK → 渲染注入上下文。
"""

import json
import os
import re
import time

from memory import MemoryStore, extract_url_hints, normalize_url
from prompts import SYSTEM_PROMPT


def _fmt_steps(steps, limit=15):
    """语义步骤 → 一句话摘要(供知识抽取时喂 LLM)。"""
    if not steps:
        return "无"
    out = []
    for s in steps[:limit]:
        act = s.get("action")
        t = s.get("target") or {}
        label = (t.get("text") or (t.get("attrs") or {}).get("placeholder")
                 or (t.get("attrs") or {}).get("name") or t.get("tag") or "")
        if act == "goto":
            out.append(f"打开 {s.get('url')}")
        elif act == "click":
            out.append(f"点击 {label}")
        elif act == "type":
            out.append(f"输入 {label}={s.get('value')}")
        elif act == "select":
            out.append(f"选择 {label}={s.get('value')}")
        elif act == "enter":
            out.append(f"回车 {label}")
        elif act == "scroll":
            out.append(f"滚动 {s.get('direction')}")
        elif act == "ask_human":
            out.append(f"请求人工: {s.get('question')}")
        elif act == "note":
            out.append(f"[提示] {s.get('text')}")
        else:
            out.append(str(s))
    return "; ".join(out)


def _parse_json_text(text):
    """从 LLM 输出里稳健地抠出 JSON(容忍 ``` 围栏/前后缀文字)。"""
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
        s = s.strip()
    try:
        return json.loads(s)
    except Exception:  # noqa: BLE001
        pass
    # 兜底: 取第一个 { 到最后一个 } 之间的子串再解析
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(s[i:j + 1])
        except Exception:  # noqa: BLE001
            return None
    return None


def _shorten_url(url, max_len=60):
    """URL 缩短: 去协议/www, 超长截断。"""
    if not url:
        return ""
    s = re.sub(r"^https?://", "", url)
    s = re.sub(r"^www\.", "", s)
    return s if len(s) <= max_len else s[:max_len - 1] + "…"


def _target_short(target, max_len=30):
    """run_script 的语义 target(str 或 dict) → 一行简短可读文本(供控制台/描述)。"""
    if isinstance(target, str):
        s = target.strip()
        return s if len(s) <= max_len else s[:max_len - 1] + "…"
    if isinstance(target, dict):
        for k in ("text", "label", "placeholder", "aria-label", "name", "value"):
            v = str(target.get(k) or "").strip()
            if v:
                return (f"{k}=" + v) if len(v) <= max_len else f"{k}=" + v[:max_len - 1] + "…"
        return repr(target)
    return str(target)


def _describe_action(name, args, tools):
    """工具调用 → 人类可读的一行描述(index 解析成元素文本/属性, 带页面上下文)。"""
    idx = args.get("index") if isinstance(args, dict) else None
    desc = tools.descriptor_for(idx) if isinstance(idx, int) else None
    text = (desc or {}).get("text", "")
    attrs = (desc or {}).get("attrs", {})
    tag = (desc or {}).get("tag", "")
    label = text or attrs.get("placeholder") or attrs.get("aria-label") or attrs.get("name") or ""
    page_url = tools.current_url() or ""
    page_title = tools.current_title() or ""
    page_tag = _shorten_url(page_url)
    if page_title:
        page_str = f"{page_title} ({page_url})" if page_url else page_title
    else:
        page_str = page_url

    if name == "goto":
        return f"🌐 打开 {args.get('url', '')}  |  {page_str}"
    if name == "click":
        detail = f"[{idx}] <{tag}> {label}" if desc else f"[{idx}] (元素已失效)"
        return f"🖱  点击 {detail}  |  {page_str}"
    if name == "type_text":
        val = args.get("text", "")
        detail = f"[{idx}] <{tag}> {label}" if desc else f"[{idx}]"
        return f"⌨️  输入 {detail} = {val!r}  |  {page_str}"
    if name == "select_option":
        val = args.get("value", "")
        detail = f"[{idx}] <{tag}> {label}" if desc else f"[{idx}]"
        return f"📋 选择 {detail} → {val!r}  |  {page_str}"
    if name == "press_enter":
        detail = f"[{idx}] <{tag}> {label}" if desc else f"[{idx}]"
        return f"⏎  回车 {detail}  |  {page_str}"
    if name == "scroll":
        return f"📜 滚动 {args.get('direction', '?')}  |  {page_str}"
    if name == "read_text":
        return f"📖 读取页面文本  |  {page_str}"
    if name == "ask_human":
        return f"🙋 请求人工: {args.get('question', '')}  |  {page_str}"
    if name == "done":
        return f"✅ 任务完成"
    if name == "run_script":
        steps = (args.get("steps") or []) if isinstance(args, dict) else []
        brief = []
        for s in steps:
            if not isinstance(s, dict):
                continue
            op = s.get("op")
            t = s.get("target") or ""
            if op == "goto":
                brief.append(f"打开 {s.get('url','')}")
            elif op == "type":
                brief.append(f"输入 {_target_short(t)}={s.get('text','')}")
            elif op == "click":
                brief.append(f"点击 {_target_short(t)}")
            elif op == "select":
                brief.append(f"选择 {_target_short(t)}→{s.get('value','')}")
            elif op == "press":
                brief.append(f"按键 {s.get('key','Enter')}")
            elif op == "scroll":
                brief.append(f"滚动 {s.get('direction','down')}")
            elif op == "sleep":
                brief.append(f"等待 {s.get('ms','')}ms")
            else:
                brief.append(str(op or s))
        return f"🎬 脚本({len(brief)}步): {' → '.join(brief)}  |  {page_str}"
    return f"{name}({args})  |  {page_str}"


class BrowserAgent:
    # 空转检测里, 动作按"是否想改变页面"分两类:
    #   活跃动作: 会改变页面状态(点/填/选/回车/跳转), 空转时权重 2;
    #   查看动作: 只读(scroll/read_text), 空转时权重 1(长页阅读不算空转)。
    ACTIVE_TOOLS = {"click", "type_text", "select_option", "press_enter", "goto", "run_script"}
    VIEWING_TOOLS = {"scroll", "read_text"}

    def __init__(self, browser, llm, model, tools, schemas, max_steps=20,
                 memory_dir=None, top_k=5, memory_extract=True,
                 stall_hint=6, stall_stop=10, embed_model=None):
        self.browser = browser
        self.llm = llm          # AsyncOpenAI 客户端
        self.model = model      # 模型名, 如 deepseek-chat
        self.tools = tools      # ToolRunner 实例
        self.schemas = schemas  # 工具 JSON schema 列表
        self.max_steps = max_steps
        self.memory_dir = memory_dir
        self.top_k = top_k                      # 检索注入的记忆条数
        self.memory_extract = memory_extract    # 任务结束是否 LLM 抽取记忆
        self.embed_model = embed_model          # embedding 模型路径(本地 BGE-M3)
        # 空转收尾阈值: 停滞分(活跃动作+2/查看+1)达到 stall_hint 注入提示, 达到 stall_stop 强制收尾。
        # 默认 6/10 ≈ 3 次"操作了但页面没变"提示, 再 2 次强制结束。
        self.stall_hint = stall_hint
        self.stall_stop = stall_stop
        # 本次任务的采集器(memory 开启时), 见 _record_*
        self._memory = None
        self._rec = None
        self._log_dir = None
        self._step_counter = 0
        # 已自动转人工的登录墙 URL(去 query)集合: 同一墙只自动接管一次,
        # 避免人工退出后页面仍未登录时下一轮又弹一次, 造成死循环。
        self._auto_asked_walls = set()

    # ---------- 入口 ----------

    async def run(self, task):
        # 初始化记忆存储(milvus-lite + 本地 BGE-M3)
        if self.memory_dir and self.embed_model:
            self._memory = MemoryStore(self.memory_dir, self.embed_model)
        else:
            self._memory = None
        # 原始证据采集器(简化: 去掉边跟踪)
        self._rec = {"pages": {}, "order": [], "current_key": None} if self._memory else None

        # 创建消息日志目录: tmp/{task_name}/
        safe_task = re.sub(r'[^\w\u4e00-\u9fff-]', '_', task)[:20]
        self._log_dir = os.path.join("tmp", safe_task)
        os.makedirs(self._log_dir, exist_ok=True)
        self._step_counter = 0

        # embedding 语义检索 + URL 精确匹配 + 时间衰减 → 注入记忆
        knowledge = None
        if self._memory:
            knowledge = await self._retrieve(task)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        if knowledge:
            messages.append({"role": "user", "content": knowledge})

        answer, complete = await self._loop(task, messages, max_steps=self.max_steps)

        # 任务结束: 用一次 LLM 调用抽取四类记忆, 写入 milvus-lite
        if self._memory and self._rec and self.memory_extract:
            await self._extract_knowledge(task, complete)
        return answer

    # ---------- 记忆: 检索 + 注入 ----------

    async def _retrieve(self, task):
        """embedding 语义检索 + URL 精确匹配 + 时间衰减 → topK → 渲染注入文本。"""
        url_hints = extract_url_hints(task)
        memories = await self._memory.search(task, k=self.top_k, url_hints=url_hints)
        if not memories:
            return None
        print(f"🧠 记忆检索命中 {len(memories)} 条(注入上下文)", flush=True)
        return self._memory.render(memories)

    # ---------- 记忆: 采集 ----------

    def _record_page(self):
        """记录当前页面访问: 建节点。observe() 之后调用。"""
        if self._rec is None:
            return
        url = self.tools.current_url()
        # 浏览器内部页(about:blank 等)不建节点:
        # 它们只是开局/跳转的中间态, 建节点会污染记忆。
        if not url or url.split(":", 1)[0] in ("about", "chrome", "edge"):
            return
        key = normalize_url(url)
        if not key:
            return
        pages = self._rec["pages"]
        rec = pages.get(key)
        if rec is None:
            rec = {"url": url, "title": self.tools.current_title(),
                   "agent_steps": [], "human_steps": [], "human_note": "", "visits": 0}
            pages[key] = rec
            self._rec["order"].append(key)
        rec["visits"] += 1
        if self.tools.current_title():
            rec["title"] = self.tools.current_title()
        self._rec["current_key"] = key

    def _record_step(self, name, args):
        """agent 工具调用 → 当前页 agent_steps。"""
        if self._rec is None:
            return
        s = self._to_semantic(name, args)
        if not s:
            return
        key = self._rec.get("current_key")
        if key and key in self._rec["pages"]:
            self._rec["pages"][key]["agent_steps"].append(s)

    def _record_human(self, question):
        """人工介入: 记录问题 + 人工步骤 + note 到当前页(理解用户行为的最强信号)。"""
        if self._rec is None:
            return
        key = self._rec.get("current_key")
        if not key or key not in self._rec["pages"]:
            return
        rec = self._rec["pages"][key]
        rec["agent_steps"].append({"action": "ask_human", "question": question})
        for hs in self.tools.last_human_steps:
            rec["human_steps"].append(hs)
        if self.tools.last_human_note:
            rec["human_note"] = self.tools.last_human_note

    # ---------- 记忆: run_script 批内每步采集 ----------

    def _ensure_page_rec(self, key, url):
        pages = self._rec["pages"]
        rec = pages.get(key)
        if rec is None:
            rec = {"url": url, "title": "", "agent_steps": [], "human_steps": [],
                   "human_note": "", "visits": 0}
            pages[key] = rec
            self._rec["order"].append(key)
        return rec

    @staticmethod
    def _script_op_to_semantic(o):
        """run_script 实际执行的一步 → 语义步骤(供记忆抽取; 与 _to_semantic 同构)。"""
        if not isinstance(o, dict):
            return None
        op = o.get("op")
        label = o.get("label") or ""
        target = {"text": label} if label else {}
        if op == "goto":
            return {"action": "goto", "url": o.get("url") or ""}
        if op == "click":
            return {"action": "click", "target": target}
        if op == "type":
            return {"action": "type", "target": target, "value": o.get("text", "")}
        if op == "select":
            return {"action": "select", "target": target, "value": o.get("value", "")}
        if op == "press":
            return {"action": "enter", "target": target, "value": o.get("key", "")}
        if op == "scroll":
            return {"action": "scroll", "direction": o.get("direction")}
        return None

    def _record_script_ops(self):
        """run_script 执行后: 把批内每步按实际 URL 归位进页面节点(跨页跳转也能记对页)。"""
        if self._rec is None:
            return
        current_key = self._rec.get("current_key")
        for o in self.tools.last_script_ops or []:
            url = (o.get("url") or "").strip()
            key = normalize_url(url) if url else current_key
            if not key:
                continue
            step = self._script_op_to_semantic(o)
            if step is None:
                continue
            rec = self._ensure_page_rec(key, url)
            rec["agent_steps"].append(step)

    # ---------- 记忆: 知识抽取(任务结束, 一次 LLM) ----------

    async def _extract_knowledge(self, task, complete):
        """把本次任务的经验抽取为四类记忆, 写入 milvus-lite。

        一次 LLM 调用产出 JSON 数组(每项带 type 字段); 失败不中断任务。
        """
        pages, order = self._rec["pages"], self._rec["order"]
        if not order:
            return
        blocks = []
        for key in order:
            p = pages[key]
            blocks.append(
                f"[页面] {p['url']}\n"
                f"标题: {p['title'] or '(未知)'}\n"
                f"agent 操作: {_fmt_steps(p['agent_steps'])}\n"
                f"[人工] 操作: {_fmt_steps(p['human_steps']) or '无'}\n"
                f"[人工] 提示: {p['human_note'] or '无'}"
            )
        prompt = (
            "以下是一次浏览器任务中访问过的页面及其操作记录。\n"
            f"任务: {task}\n任务是否完成: {'完成' if complete else '未完成'}\n\n"
            + "\n\n".join(blocks)
            + "\n\n请从中提取有价值的记忆, 输出 JSON 数组, 每条包含 type 字段:\n"
            "1. type=\"web_page\": 网页知识 → url, title, purpose, when_use, how_to(数组)\n"
            "2. type=\"user_pref\": 用户偏好 → category(login/form/exam/language/general), content, related_domains(数组)\n"
            "3. type=\"task_pattern\": 任务模式 → task_type(exam/form/login/data/navigate), description, typical_steps(数组), related_domains(数组)\n"
            "4. type=\"failure_lesson\": 失败教训 → scenario, lesson, severity(high/medium/low), related_domains(数组)\n"
            "规则: 用中文; 人工介入步骤优先级最高; 失败/未完成的任务必须提取 failure_lesson; "
            "user_pref 只能从人工介入步骤(human_steps/human_note)中提取, 不能从 agent 操作行为推断; "
            "related_domains 从 URL 中提取域名; 重复/无价值的信息省略; 只输出 JSON, 不要任何多余文字。"
        )
        try:
            resp = await self.llm.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是记忆抽取器, 只输出 JSON。"},
                    {"role": "user", "content": prompt},
                ],
            )
            data = _parse_json_text(resp.choices[0].message.content or "")
            if not isinstance(data, list):
                print("⚠️ 记忆抽取: LLM 未返回有效 JSON", flush=True)
                return

            # 逐条插入记忆(内部会自动去重/合并)
            count = 0
            for item in data:
                if not isinstance(item, dict):
                    continue
                memory_type = item.get("type")
                if not memory_type:
                    continue
                # 为 web_page 补充 source_task
                if memory_type == "web_page":
                    item["source_task"] = task
                elif memory_type == "failure_lesson":
                    item["source_task"] = task
                await self._memory.insert(memory_type, item)
                count += 1

            print(f"💾 已抽取 {count} 条记忆 -> {self._memory.db_path}", flush=True)
        except Exception as e:  # noqa: BLE001 抽取失败不崩
            print(f"⚠️ 记忆抽取失败: {e}", flush=True)

    # ---------- 消息日志 ----------

    def _save_messages(self, step, send_messages):
        """将发给 LLM 的 messages 保存到 tmp/{task}/ 目录下。"""
        if not self._log_dir:
            return
        try:
            filename = f"step_{step:04d}.json"
            filepath = os.path.join(self._log_dir, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump({
                    "step": step,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "messages": send_messages,
                }, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    # ---------- 主循环 ----------

    @staticmethod
    def _trim_messages(messages, max_bytes=800_000):
        """裁剪历史消息, 防止请求体超过代理上传限制(~1MB)。
        保留: system + 原始任务 + 最近的消息。从前往后丢弃中间历史。
        """
        total = sum(len(json.dumps(m, ensure_ascii=False).encode("utf-8", errors="replace"))
                    for m in messages)
        if total <= max_bytes:
            return messages

        # 保留前 2 条(system + 原始任务), 从尾部往回累加
        keep_head = messages[:2]
        rest = messages[2:]
        kept = []
        size = sum(len(json.dumps(m, ensure_ascii=False).encode("utf-8", errors="replace"))
                   for m in keep_head)
        for m in reversed(rest):
            m_size = len(json.dumps(m, ensure_ascii=False).encode("utf-8", errors="replace"))
            if size + m_size > max_bytes:
                break
            kept.append(m)
            size += m_size

        kept.reverse()
        result = keep_head + kept
        if len(result) < len(messages):
            result.insert(2, {"role": "user",
                              "content": "(较早的操作历史已省略, 请基于当前页面状态继续)"})
        return result

    async def _loop(self, task, messages, max_steps):
        """主循环。返回 (answer, complete): complete 表示任务是否按预期完成。"""
        obs_index = None  # 跟踪当前观察消息在 messages 中的位置, 每轮替换而非追加

        # ---- 空转收尾状态(任务结束机制, 见 Agent.md) ----
        stalled = 0        # 停滞分: 活跃动作做了但签名没变 +2, 查看 +1, 签名变化归零
        hint_given = False  # 本段空转是否已注入过提示(只提示一次)
        prev_sig = None    # 上一轮观察签名
        prev_tool = None   # 上一轮执行的动作(决定活跃/查看权重)

        for step in range(max_steps):
            # 观察: 刷新快照, 替换上一轮观察(避免上下文无限膨胀触发代理上传限制)
            obs = await self.tools.observe()
            if self._rec:
                self._record_page()
            obs_msg = {"role": "user", "content": "【当前页面状态】\n" + obs}
            if obs_index is not None and obs_index < len(messages):
                messages[obs_index] = obs_msg
            else:
                obs_index = len(messages)
                messages.append(obs_msg)

            # ---- 登录墙自动接管: 命中登录页/登录弹窗, 不等 LLM 直接请求人工登录 ----
            wall = self.tools.obstacle_hint()
            if wall:
                wall_key = (self.tools.current_url() or "").split("?")[0] or "wall"
                if wall_key not in self._auto_asked_walls:
                    self._auto_asked_walls.add(wall_key)
                    question = (f"检测到需要登录({wall})。请直接在浏览器里完成登录"
                                "(扫码/账号密码均可), 完成后点击页面顶部的[退出接管]按钮。")
                    print(f"⚠️ 自动接管: {question}", flush=True)
                    await self.tools.run("ask_human", {"question": question})
                    self._record_human(question)
                    # 人工登录后重新观察, 以最新状态进入本轮 LLM; 同时重置停滞判定
                    obs = await self.tools.observe()
                    if self._rec:
                        self._record_page()
                    obs_msg = {"role": "user", "content": "【当前页面状态】\n" + obs}
                    if obs_index is not None and obs_index < len(messages):
                        messages[obs_index] = obs_msg
                    messages.append({"role": "system", "content":
                        "系统检测到登录墙并已自动请求人工登录。人工操作已完成, "
                        "请基于最新页面状态继续执行任务。"})
                    stalled = 0
                    hint_given = False
                    prev_sig = None

            # ---- 空转检测: 上轮动作后页面签名是否变化 ----
            sig = self.tools.observation_signature()
            if prev_sig is not None and prev_tool is not None and sig == prev_sig:
                if prev_tool in self.ACTIVE_TOOLS:
                    stalled += 2
                elif prev_tool in self.VIEWING_TOOLS:
                    stalled += 1
                # 提示后仍空转到 stop → 强制收尾(优雅总结)
                if stalled >= self.stall_stop and hint_given:
                    answer = await self._finalize(
                        task, messages, reason=f"连续 {stalled} 步页面状态未变化(最后操作: {prev_tool})")
                    return answer, False
                # 首次达到 hint → 注入一条提示, 给模型一次申辩/收尾机会
                if stalled >= self.stall_hint and not hint_given:
                    messages.append({"role": "system", "content":
                        f"⚠️ 系统检测到: 你已经连续 {stalled} 步没有让页面状态发生变化(最后操作: {prev_tool})。"
                        "如果任务已完成, 请立即调用 done(answer) 总结结果; "
                        "如果确实还需继续, 请说明你要做什么, 并采取能改变页面状态的新操作, 不要重复。"})
                    hint_given = True
            elif sig != prev_sig:
                stalled = 0
                hint_given = False
            prev_sig = sig

            # 裁剪历史消息, 防止请求体超过代理上传限制(~1MB)
            send_messages = self._trim_messages(messages)
            self._save_messages(self._step_counter, send_messages)
            self._step_counter += 1

            resp = await self.llm.chat.completions.create(
                model=self.model,
                messages=send_messages,
                tools=self.schemas,
                tool_choice="auto",
            )
            msg = resp.choices[0].message

            if not msg.tool_calls:
                # 模型没要调用工具 → 它输出的内容就是最终答案
                answer = (msg.content or "").strip() or "任务结束(模型未给出更多操作)"
                return answer, True

            messages.append({k: v for k, v in msg.model_dump(exclude_none=True).items()})

            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                desc = _describe_action(name, args, self.tools)
                print(f"[STEP {step}] {desc}", flush=True)

                if name == "done":
                    answer = args.get("answer") or "任务完成"
                    return answer, True

                result = await self.tools.run(name, args)

                if name == "ask_human":
                    self._record_human(args.get("question", ""))
                    # 人工介入后重新出发: 重置停滞状态, 下一轮以新基线判定
                    stalled = 0
                    hint_given = False
                    prev_sig = None
                elif name == "run_script":
                    # 批内每步都已执行, 逐条录入采集器(页面节点按每步实际 URL 归位)
                    self._record_script_ops()
                else:
                    self._record_step(name, args)

                messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
                prev_tool = name

        # 达到最大步数: 不再生硬报错, 走一次无工具总结收尾
        answer = await self._finalize(task, messages, reason=f"达到最大步数({max_steps})")
        return answer, False

    async def _finalize(self, task, messages, reason):
        """任务判定结束: 做一次无工具 LLM 调用, 让模型总结当前成果作为最终答案。

        比直接返回"达到最大步数"友好: 用户能拿到一份真实进展总结;
        即便判断失误强制收尾, 模型也能说明卡在哪里。
        """
        send_messages = self._trim_messages(messages) + [
            {"role": "user", "content":
                f"任务判定结束: {reason}。请总结你目前已完成的成果; "
                "如果任务实际尚未完成, 请说明卡在哪里、还差什么。不要调用任何工具。"},
        ]
        self._save_messages(self._step_counter, send_messages)
        self._step_counter += 1
        try:
            resp = await self.llm.chat.completions.create(
                model=self.model,
                messages=send_messages,
                tools=self.schemas,
                tool_choice="none",
            )
            answer = (resp.choices[0].message.content or "").strip() or reason
        except Exception:  # noqa: BLE001 总结调用失败也不能崩
            answer = reason
        return answer

    # ---------- 辅助 ----------

    def _to_semantic(self, name, args):
        """工具调用 → 语义步骤(供知识采集)。index 转成快照里的 descriptor。"""
        if not isinstance(args, dict):
            return None
        if name == "goto":
            return {"action": "goto", "url": args.get("url")}
        if name == "scroll":
            return {"action": "scroll", "direction": args.get("direction")}
        if name == "click":
            desc = self.tools.descriptor_for(args.get("index"))
            return {"action": "click", "target": desc or {}}
        if name == "press_enter":
            desc = self.tools.descriptor_for(args.get("index"))
            return {"action": "enter", "target": desc or {}}
        if name == "type_text":
            desc = self.tools.descriptor_for(args.get("index"))
            return {"action": "type", "target": desc or {}, "value": args.get("text")}
        if name == "select_option":
            desc = self.tools.descriptor_for(args.get("index"))
            return {"action": "select", "target": desc or {}, "value": args.get("value")}
        return None
