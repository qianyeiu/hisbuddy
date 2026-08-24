"""Agent Loop: 观察 → 思考(LLM) → 行动(工具) → 再观察。

LLM 只负责决策(选工具和参数), Playwright 通过 ToolRunner 执行。
每次迭代把最新快照追加进上下文, 让模型基于真实页面状态行动。

记忆 = 网页知识图(见 memory.py), 不再回放旧动作:
- 任务中采集访问的页面/agent 动作/人工介入步骤(note), 任务结束用一次 LLM 调用
  总结成节点知识(用途/何时用/如何做) + 导航边, 写入 knowledge.json;
- 新请求进来先做意图分析 → topK 检索相关网页 → 渲染成【历史网页知识】注入上下文。
"""

import json
import re

from memory import KnowledgeGraph, normalize_url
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


class BrowserAgent:
    # 空转检测里, 动作按"是否想改变页面"分两类:
    #   活跃动作: 会改变页面状态(点/填/选/回车/跳转), 空转时权重 2;
    #   查看动作: 只读(scroll/read_text), 空转时权重 1(长页阅读不算空转)。
    ACTIVE_TOOLS = {"click", "type_text", "select_option", "press_enter", "goto"}
    VIEWING_TOOLS = {"scroll", "read_text"}

    def __init__(self, browser, llm, model, tools, schemas, max_steps=20,
                 memory_dir=None, top_k=3, knowledge_extract=True,
                 stall_hint=6, stall_stop=10):
        self.browser = browser
        self.llm = llm          # AsyncOpenAI 客户端
        self.model = model      # 模型名, 如 deepseek-chat
        self.tools = tools      # ToolRunner 实例
        self.schemas = schemas  # 工具 JSON schema 列表
        self.max_steps = max_steps
        self.memory_dir = memory_dir
        self.top_k = top_k                      # 检索注入的网页知识条数
        self.knowledge_extract = knowledge_extract  # 任务结束是否 LLM 抽取知识
        # 空转收尾阈值: 停滞分(活跃动作+2/查看+1)达到 stall_hint 注入提示, 达到 stall_stop 强制收尾。
        # 默认 6/10 ≈ 3 次"操作了但页面没变"提示, 再 2 次强制结束。
        self.stall_hint = stall_hint
        self.stall_stop = stall_stop
        # 本次任务的采集器(memory 开启时), 见 _record_*
        self._graph = None
        self._rec = None

    # ---------- 入口 ----------

    async def run(self, task):
        self._graph = KnowledgeGraph(self.memory_dir).load() if self.memory_dir else None
        self._rec = {"pages": {}, "order": [], "edges": [],
                     "current_key": None, "prev_key": None} if self.memory_dir else None

        # 意图分析 → topK 检索 → 注入网页知识
        knowledge = None
        if self._graph and self._graph.nodes:
            knowledge = await self._retrieve(task)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        if knowledge:
            messages.append({"role": "user", "content": knowledge})

        answer, complete = await self._loop(task, messages, max_steps=self.max_steps)

        # 任务结束: 用一次 LLM 调用把本次访问的页面总结成节点知识, 写入知识图
        if self._graph and self._rec and self.knowledge_extract:
            await self._extract_knowledge(task, complete)
        return answer

    # ---------- 记忆: 检索 + 注入 ----------

    async def _retrieve(self, task):
        """意图分析 → 检索 topK → 渲染注入文本。返回注入文本, 无命中返回 None。"""
        features = await self._intent_analysis(task)
        top = self._graph.retrieve_topk(features, task, k=self.top_k)
        if not top:
            return None
        print(f"🧠 记忆检索命中 {len(top)} 个网页知识(注入上下文)", flush=True)
        return self._graph.render_knowledge(top)

    async def _intent_analysis(self, task):
        """一次 LLM 调用提取意图特征(JSON), 供节点打分。失败返回空 dict(退纯词面检索)。"""
        prompt = (
            f"用户请求: {task}\n\n"
            "提取意图特征, 只输出 JSON(不要任何多余文字), 格式:\n"
            '{"intent":"一句话概括用户意图","keywords":["关键词3-8个"],'
            '"entities":["具体实体/站点名,如 京东、12306"],'
            '"task_type":"exam|form|login|data|navigate|other 之一",'
            '"url_hints":["请求中出现的 URL 或域名线索, 没有则为空数组"]}'
        )
        try:
            resp = await self.llm.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是意图分析器, 只输出 JSON。"},
                    {"role": "user", "content": prompt},
                ],
            )
            features = _parse_json_text(resp.choices[0].message.content or "")
            if isinstance(features, dict):
                return features
        except Exception:  # noqa: BLE001 LLM 失败退词面检索
            pass
        return {}

    # ---------- 记忆: 采集 ----------

    def _record_page(self):
        """记录当前页面访问: 建节点、URL 变化时记导航边。observe() 之后调用。"""
        if self._rec is None:
            return
        url = self.tools.current_url()
        # 浏览器内部页(about:blank 等)不建节点, 也不作为导航起点:
        # 它们只是开局/跳转的中间态, 建节点会污染知识图。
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
        prev = self._rec["prev_key"]
        if prev and prev != key and (prev, key) not in self._rec["edges"]:
            self._rec["edges"].append((prev, key))
        self._rec["prev_key"] = key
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

    # ---------- 记忆: 知识抽取(任务结束, 一次 LLM) ----------

    async def _extract_knowledge(self, task, complete):
        """把本次访问的页面总结成节点知识(用途/何时用/如何做), 写入知识图。

        一次 LLM 调用产出 JSON 数组; 失败则只存原始证据(无语义总结), 不中断任务。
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
            + "\n\n请总结每个页面的知识, 只输出 JSON 数组(不要任何多余文字), 每项:\n"
            '[{"url":"原始URL(不要改动)","purpose":"这个网页是做什么的(一句话)",'
            '"when_use":"什么时候要用到这个页面(一句话)","how_to":["在该页面完成任务的3-6条关键步骤"]}]\n'
            "规则: 用中文; 人工介入步骤优先级最高, 最能反映真实操作路径; 无法总结的页面省略。"
        )
        knowledge_map = {}
        try:
            resp = await self.llm.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是网页知识总结器, 只输出 JSON。"},
                    {"role": "user", "content": prompt},
                ],
            )
            data = _parse_json_text(resp.choices[0].message.content or "")
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and item.get("url"):
                        knowledge_map[normalize_url(item["url"])] = item
            else:
                print("⚠️ 知识抽取: LLM 未返回有效 JSON, 仅存原始证据", flush=True)
        except Exception as e:  # noqa: BLE001 抽取失败不崩, 只存证据
            print(f"⚠️ 知识抽取失败(仅存原始证据): {e}", flush=True)

        for key in order:
            p = pages[key]
            kn = knowledge_map.get(key) or {}
            self._graph.upsert_node(
                p["url"], title=p.get("title"),
                purpose=kn.get("purpose"), when_use=kn.get("when_use"),
                how_to=kn.get("how_to"), task=task)
            self._graph.add_evidence(
                p["url"],
                agent_steps=p.get("agent_steps"),
                human_steps=p.get("human_steps"),
                human_note=p.get("human_note"))
        for f, t in self._rec.get("edges", []):
            self._graph.add_edge(f, t)
        self._graph.save()
        print(f"💾 已更新网页知识图: {len(self._graph.nodes)} 节点 / "
              f"{len(self._graph.edges)} 边 -> {self._graph.path}", flush=True)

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
                print(f"[STEP {step}] {name}({args})", flush=True)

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
