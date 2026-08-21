"""记忆回放: 把语义步骤 trace 确定性执行一遍。

不依赖 LLM, 用 match_target 把 trace 里的语义目标(文本/属性)匹配到
当前页面快照的 [index], 再复用现有 ToolRunner 的动作工具执行。

导航/选择类步骤自动回放; 遇到第一个 type(填内容)即暂停交给 LLM 重填,
避免旧任务的内容被照搬(用户已确认此策略)。
"""

import re
from dataclasses import dataclass


def _norm(s):
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def match_target(meta_list, target):
    """在当前快照 meta 里为语义 target 找最匹配的 index。

    target 结构 = COLLECT_JS 产出的 {tag, attrs, text}。
    打分: 文本完全匹配 +6 / 互相包含 +4; placeholder/name/aria-label 各 +4;
    id/href 各 +5; 标签一致 +1; 输入类软约束 +1。阈值 4, 取最高分首个。
    返回 index, 无命中返回 None。
    """
    target = target or {}
    attrs = target.get("attrs") or {}
    t_tag = target.get("tag")
    t_text = _norm(target.get("text"))
    t_ph = _norm(attrs.get("placeholder"))
    t_name = _norm(attrs.get("name"))
    t_id = _norm(attrs.get("id"))
    t_aria = _norm(attrs.get("aria-label"))
    t_href = _norm(attrs.get("href"))

    best, best_score = None, 0
    for i, m in enumerate(meta_list or []):
        mattrs = m.get("attrs") or {}
        score = 0
        m_text = _norm(m.get("text"))
        m_ph = _norm(mattrs.get("placeholder"))
        m_name = _norm(mattrs.get("name"))
        m_id = _norm(mattrs.get("id"))
        m_aria = _norm(mattrs.get("aria-label"))
        m_href = _norm(mattrs.get("href"))
        if t_text:
            if m_text == t_text:
                score += 6
            elif t_text in m_text or (m_text and m_text in t_text):
                score += 4
        if t_ph and m_ph == t_ph:
            score += 4
        if t_name and m_name == t_name:
            score += 4
        if t_id and m_id == t_id:
            score += 5
        if t_aria and m_aria == t_aria:
            score += 4
        if t_href and m_href == t_href:
            score += 5
        if t_tag and m.get("tag") == t_tag:
            score += 1
        if t_tag in ("input", "textarea") and m.get("tag") in ("input", "textarea"):
            score += 1
        if score > best_score:
            best, best_score = i, score
    if best is None or best_score < 4:
        return None
    return best


@dataclass
class ReplayResult:
    ok: bool
    done: int = 0          # 已成功执行的步数
    pause_at_type: bool = False  # 在第一个 type 处按设计暂停
    reason: str = ""


class ReplayEngine:
    def __init__(self, browser, tools):
        self.browser = browser
        self.tools = tools

    async def try_replay(self, steps):
        """逐条执行语义步骤, 返回 ReplayResult。"""
        for i, st in enumerate(steps):
            act = st.get("action")
            if act in ("note", "scroll"):
                continue

            if act in ("goto", "navigate"):
                url = st.get("url")
                if url and self.browser.page.url != url:
                    await self.tools.run("goto", {"url": url})
                continue

            if act == "type":
                # 按设计: 导航/选择自动跑完, 填内容交给 LLM 按新任务重填
                return ReplayResult(ok=True, done=i, pause_at_type=True, reason=f"第{i + 1}步为填内容, 交给 LLM")

            # 非可执行动作(ask_human 标记、read_text、其他未知)直接跳过
            if act not in ("click", "select", "enter"):
                continue

            await self.tools.observe()
            idx = match_target(self.tools.current_meta(), st.get("target") or {})
            if idx is None:
                return ReplayResult(ok=False, done=i,
                                    reason=f"第{i + 1}步[{act}]找不到目标元素")

            if act == "click":
                await self.tools.run("click", {"index": idx})
            elif act == "select":
                await self.tools.run("select_option", {"index": idx, "value": st.get("value", "")})
            elif act == "enter":
                await self.tools.run("press_enter", {"index": idx})
            else:
                continue

        return ReplayResult(ok=True, done=len(steps))
