"""Agent Loop: 观察 → 思考(LLM) → 行动(工具) → 再观察。

LLM 只负责决策(选工具和参数), Playwright 通过 ToolRunner 执行。
每次迭代把最新快照追加进上下文, 让模型基于真实页面状态行动。

新增: 任务记忆。启动时先尝试匹配记忆并按语义步骤自动回放
(导航/选择部分确定性执行, 遇到第一个"填内容"步骤交给 LLM 重填),
回放中断或没有记忆时走普通 LLM 循环; 期间每个工具调用与人工介入的
操作都会被录成语义 trace, 任务完成(或达到步数)时存入 memory。
"""

import json

from memory import MemoryStore
from prompts import SYSTEM_PROMPT
from replay import ReplayEngine


class BrowserAgent:
    def __init__(self, browser, llm, model, tools, schemas, max_steps=20,
                 memory_dir=None, replay_confirm=True):
        self.browser = browser
        self.llm = llm          # AsyncOpenAI 客户端
        self.model = model      # 模型名, 如 deepseek-chat
        self.tools = tools      # ToolRunner 实例
        self.schemas = schemas  # 工具 JSON schema 列表
        self.max_steps = max_steps
        self.memory_dir = memory_dir
        self.replay_confirm = replay_confirm

    # ---------- 入口 ----------

    async def run(self, task):
        self._store = MemoryStore(self.memory_dir) if self.memory_dir else None

        match = self._store.find_best_match(task) if self._store else None
        if match and (not self.replay_confirm or self._confirm_replay(task, match)):
            engine = ReplayEngine(self.browser, self.tools)
            outcome = await engine.try_replay(match["steps"])
            if outcome.ok:
                print(f"✅ 已按记忆自动执行到第 {outcome.done} 步, 交给 LLM 按新任务收尾…", flush=True)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content":
                        f"{task}\n\n任务已按之前记录的相似任务自动执行了导航/选择部分。"
                        f"请观察当前页面, 按本任务要求填写剩余表单内容并完成提交, "
                        f"最后调用 done(answer) 给出最终答复。"},
                ]
                return await self._loop(task, messages, max_steps=8, record_trace=False)

            print(f"⚠️ 记忆回放中断(第 {outcome.done + 1} 步: {outcome.reason}), 转为 Agent 继续…", flush=True)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task},
                {"role": "user", "content":
                    f"之前有相似任务的记忆, 自动执行到第 {outcome.done + 1} 步({outcome.reason})时失败。"
                    f"请基于当前页面状态继续完成剩余部分。若再次遇到需要人工决策的地方, 调用 ask_human。"},
            ]
            return await self._loop(task, messages, max_steps=self.max_steps, record_trace=True)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        return await self._loop(task, messages, max_steps=self.max_steps, record_trace=True)

    def _confirm_replay(self, task, match):
        try:
            ans = input(
                f"🧠 发现相似任务记忆 \"{match['title']}\""
                f"({len(match['steps'])} 步, 相似度 {match['score']:.0%}), "
                f"是否按记忆自动执行? [Y/n]: ")
            return ans.strip().lower() not in ("n", "no")
        except Exception:  # noqa: BLE001 非交互环境默认执行
            return True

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

    async def _loop(self, task, messages, max_steps, record_trace):
        trace = []
        obs_index = None  # 跟踪当前观察消息在 messages 中的位置, 每轮替换而非追加
        for step in range(max_steps):
            # 观察: 刷新快照, 替换上一轮观察(避免上下文无限膨胀触发代理上传限制)
            obs = await self.tools.observe()
            obs_msg = {"role": "user", "content": "【当前页面状态】\n" + obs}
            if obs_index is not None and obs_index < len(messages):
                messages[obs_index] = obs_msg
            else:
                obs_index = len(messages)
                messages.append(obs_msg)

            # 裁剪历史消息, 防止请求体超过代理上传限制(~1MB)
            send_messages = self._trim_messages(messages)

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
                if record_trace:
                    self._save(task, trace, complete=True)
                return answer

            messages.append({k: v for k, v in msg.model_dump(exclude_none=True).items()})

            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                print(f"[STEP {step}] {name}({args})", flush=True)

                if name == "done":
                    answer = args.get("answer") or "任务完成"
                    if record_trace:
                        self._save(task, trace, complete=True)
                    return answer

                result = await self.tools.run(name, args)

                if name == "ask_human":
                    trace.append({"action": "ask_human", "question": args.get("question", "")})
                    for hs in self.tools.last_human_steps:
                        trace.append(hs)
                    if self.tools.last_human_note:
                        trace.append({"action": "note", "text": "人工提示: " + self.tools.last_human_note})
                else:
                    s = self._to_semantic(name, args)
                    if s:
                        trace.append(s)

                messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})

        if record_trace and trace:
            self._save(task, trace, complete=False)
        return "达到最大步数, 任务未完成"

    # ---------- 辅助 ----------

    def _save(self, task, trace, complete):
        if not self._store or not trace:
            return
        self._store.save(task, trace, complete=complete)
        print(f"💾 已保存记忆 ({len(trace)} 步, 完成={complete}) -> {self._store.last_path}", flush=True)

    def _to_semantic(self, name, args):
        """工具调用 → 语义步骤(供记忆回放)。index 转成快照里的 descriptor。"""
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
