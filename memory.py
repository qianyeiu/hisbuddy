"""网页知识图: 记忆 = 网页拓扑图(节点=网页, 边=网页间关联)。

设计动机(用户确认): 人工介入/操作录制的价值是"理解网页与用户行为",
而非回放旧动作。所以记忆不再存"任务 trace", 而沉淀为可检索的网页知识:

  节点 = 一个网页(按归一化 URL 归并): 基本信息 / 用途(做什么) / 何时用 /
        如何在当前页完成任务(how_to, LLM 总结) / 访问证据(agent+人工操作)。
  边   = 网页间关联(导航跳转), 任务中确定性记录。

请求时: agent 先做意图分析 → retrieve_topk 检索相关节点 → 渲染成
【历史网页知识】注入上下文(见 agent.py::run)。

文件: <directory>/knowledge.json, 单文件原子写。
"""

import json
import os
import re
from datetime import datetime
from urllib.parse import urlunsplit, urlsplit

# 归一化时丢弃的"跟踪类"查询参数(同页不同 URL 归并成一个节点)
_TRACKING_KEYS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "spm", "spm_id_from", "_t", "t", "from", "source", "ref", "refer",
}


def fingerprint(text):
    """文本 → 归一化 token 集合(中文按单字, 英文按词≥2 字符)。

    用于节点知识(purpose/when_use/how_to)与任务/意图文本的词面重叠打分。
    例: "考试" → {考, 试}; "exam" → {exam}
    """
    s = (text or "").lower()
    tokens = set()
    for tok in re.findall(r"[a-z0-9]{2,}", s):
        tokens.add(tok)
    for ch in s:
        if "一" <= ch <= "鿿":
            tokens.add(ch)
    return tokens


def normalize_url(url):
    """URL → 归一化 key: 去 fragment、丢跟踪参数, 保留 scheme+netloc+path+其余 query。

    https://x.com/a?utm_source=b&id=1#top → https://x.com/a?id=1
    同页不同 URL(带跟踪参数/锚点)归并为一个节点。
    """
    try:
        parts = urlsplit(url or "")
    except Exception:  # noqa: BLE001 畸形 URL 原样返回
        return (url or "").strip().rstrip("#")
    if not parts.scheme:
        return (url or "").strip().rstrip("#")
    kept = []
    for kv in (parts.query.split("&") if parts.query else []):
        key = kv.split("=", 1)[0].lower()
        if key in _TRACKING_KEYS:
            continue
        kept.append(kv)
    query = "&".join(kept)
    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", query, ""))


def _now():
    return datetime.now().isoformat(timespec="seconds")


class KnowledgeGraph:
    """网页知识图: nodes(归一化 URL → 节点) + edges(导航关联)。

    用法:
      g = KnowledgeGraph("memories"); g.load()
      g.upsert_node(url, title=..., purpose=..., when_use=..., how_to=..., task=...)
      g.add_edge(from_url, to_url)
      g.add_evidence(url, agent_steps=[...], human_steps=[...], human_note="...")
      g.save()
      g.retrieve_topk(intent_features, task, k=3)  # → 相关节点列表
      g.render_knowledge(nodes)                    # → 注入文本
    """

    # 每页保留的证据步数上限(防文件无限膨胀)
    MAX_EVIDENCE_STEPS = 20

    def __init__(self, directory):
        self.directory = directory
        self.path = os.path.join(directory, "knowledge.json")
        self.nodes = {}    # norm_url → 节点 dict
        self.edges = []    # [{from, to, type, count}]
        os.makedirs(directory, exist_ok=True)

    # ---------- 持久化 ----------

    def load(self):
        """从 knowledge.json 加载(不存在则空图)。返回 self 便于链式。"""
        self.nodes, self.edges = {}, []
        if os.path.isfile(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    data = json.load(f)
                self.nodes = data.get("nodes") or {}
                self.edges = data.get("edges") or []
            except Exception:  # noqa: BLE001 坏文件当空图, 不崩
                pass
        return self

    def save(self):
        """原子写回 knowledge.json(先写临时文件再 rename)。"""
        os.makedirs(self.directory, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"nodes": self.nodes, "edges": self.edges},
                      f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    # ---------- 节点 ----------

    def _ensure(self, url):
        key = normalize_url(url)
        node = self.nodes.get(key)
        if node is None:
            node = {
                "url": url,
                "title": "",
                "domain": "",
                "purpose": "",          # 这个网页是做什么的(LLM 总结)
                "when_use": "",         # 什么时候要用到这个网页
                "how_to": [],           # 如何在此页完成特定任务
                "visit_count": 0,       # 被任务访问过的次数
                "tasks": [],            # 触发过该页的任务描述
                "created": _now(),
                "updated": _now(),
                "evidence": {
                    "agent_steps": [],  # agent 自动操作(语义步骤)
                    "human_steps": [],  # 人工介入步骤(理解用户行为的最强信号)
                    "human_note": "",   # 人工提示 note
                },
            }
            self.nodes[key] = node
        return node

    def upsert_node(self, url, title=None, purpose=None, when_use=None,
                    how_to=None, task=None):
        """记录一次访问并合并 LLM 抽取的知识。非空字段覆盖, 空字段保留旧值。"""
        node = self._ensure(url)
        if title:
            node["title"] = title
        if not node["domain"]:
            try:
                node["domain"] = urlsplit(node["url"]).netloc
            except Exception:  # noqa: BLE001
                pass
        if purpose:
            node["purpose"] = purpose
        if when_use:
            node["when_use"] = when_use
        if how_to:
            node["how_to"] = list(how_to)
        if task and task not in node["tasks"]:
            node["tasks"].append(task)
        node["visit_count"] += 1
        node["updated"] = _now()
        return node

    def add_evidence(self, url, agent_steps=None, human_steps=None, human_note=None):
        """追加访问证据(原始步骤/人工介入), 只保留最近若干步。"""
        node = self._ensure(url)
        ev = node["evidence"]
        if agent_steps:
            ev["agent_steps"] = (ev["agent_steps"] + list(agent_steps))[-self.MAX_EVIDENCE_STEPS:]
        if human_steps:
            ev["human_steps"] = (ev["human_steps"] + list(human_steps))[-self.MAX_EVIDENCE_STEPS:]
        if human_note:
            ev["human_note"] = human_note
        node["updated"] = _now()
        return node

    # ---------- 边 ----------

    def add_edge(self, from_url, to_url, etype="navigate"):
        """记录一条网页间关联(导航跳转)。同 (from,to,type) 合并计数。"""
        f, t = normalize_url(from_url), normalize_url(to_url)
        if not f or not t or f == t:
            return
        for e in self.edges:
            if e["from"] == f and e["to"] == t and e["type"] == etype:
                e["count"] += 1
                return
        self.edges.append({"from": f, "to": t, "type": etype, "count": 1})

    def neighbors(self, url):
        """节点的一跳邻居(含入边与出边): 返回 [(edge, node, other_url)]。

        网页间关联是双向的(从 A 到 B 的边, 对 B 来说也意味着和 A 有关),
        检索/注入时两边都能展开。other_url 是归一化后的对端 URL, 供渲染。
        """
        key = normalize_url(url)
        out = []
        for e in self.edges:
            if e["from"] == key:
                if e["to"] in self.nodes:
                    out.append((e, self.nodes[e["to"]], e["to"]))
            elif e["to"] == key:
                if e["from"] in self.nodes:
                    out.append((e, self.nodes[e["from"]], e["from"]))
        return out

    # ---------- 检索 + 渲染 ----------

    def retrieve_topk(self, features, task, k=3):
        """意图分析结果(features) → 相关节点 topK(含分数)。

        打分: url_hints 命中域名/URL 权重最高; 其次节点知识(purpose/when_use/how_to)
        与意图词面重叠; 访问次数小加成。低于 MIN_SCORE 视为无关。
        返回 [(score, node), ...] 降序。
        """
        q_text = " ".join([
            features.get("intent", ""),
            *[str(x) for x in features.get("keywords", [])],
            *[str(x) for x in features.get("entities", [])],
            features.get("task_type", ""),
        ])
        q_tokens = fingerprint(q_text) or fingerprint(task)
        url_hints = [str(h).lower() for h in features.get("url_hints", []) if h]

        scored = []
        for key, node in self.nodes.items():
            s = 0.0
            url_l = (node.get("url") or "").lower()
            dom = (node.get("domain") or "").lower()
            if any(h and (h in url_l or h in dom) for h in url_hints):
                s += 6.0
            n_text = " ".join([
                node.get("purpose", ""),
                node.get("when_use", ""),
                " ".join(node.get("how_to") or []),
            ])
            n_tokens = fingerprint(n_text)
            if q_tokens and n_tokens:
                s += len(q_tokens & n_tokens) / len(q_tokens) * 5.0
            s += min(node.get("visit_count", 0), 5) * 0.1
            if s >= self.MIN_SCORE:
                scored.append((s, node))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:k]

    MIN_SCORE = 1.0

    def render_knowledge(self, nodes):
        """把命中的节点(含一跳邻居)渲染成注入上下文的文本。"""
        lines = ["【历史网页知识(记忆)】"]
        for _, node in nodes:
            title = node.get("title") or ""
            lines.append(f"· 页面: {node['url']}" + (f" ({title})" if title else ""))
            if node.get("purpose"):
                lines.append(f"  用途: {node['purpose']}")
            if node.get("when_use"):
                lines.append(f"  何时用: {node['when_use']}")
            for h in (node.get("how_to") or [])[:4]:
                lines.append(f"  怎么做: {h}")
            for e, nb, other in self.neighbors(node["url"])[:3]:
                t = nb.get("title") or ""
                lines.append(f"  关联: ↔ {other}" + (f" ({t})" if t else ""))
        return "\n".join(lines)
