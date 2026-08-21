"""任务记忆: 语义步骤 trace 的落盘 / 加载 / 相似度匹配。

一条记忆 = { task, title, created, complete, steps: [...] }
steps 元素统一格式(人工录制与 agent 动作共用):
  {"action": "goto",    "url": ...}
  {"action": "click",   "target": {tag, attrs, text}}
  {"action": "type",    "target": {...}, "value": ...}
  {"action": "select",  "target": {...}, "value": ...}
  {"action": "enter",   "target": {...}}
  {"action": "navigate","url": ...}
  {"action": "note",    "text": ...}
"""

import json
import os
import re
from datetime import datetime


def _first_sentence(text):
    """取任务文本的核心意图(首句, 截 60 字符), 用作匹配基准。

    用户任务常带一长串指令("...打开平台页面, 然后请用户人工选择..."),
    首句通常已含核心意图("在需求平台增加一个需求"), 用它做分母匹配更稳。
    """
    s = (text or "").strip()
    for sep in ("。", "；", "？", "!", "\n"):
        idx = s.find(sep)
        if idx > 0:
            s = s[:idx]
    return s[:60]


def fingerprint(text):
    """任务文本 → 归一化 token 集合。

    英文按词(≥2 字符), 中文按单字, 便于跨措辞匹配。
    例: "在需求平台增加需求" → {在, 需, 求, 平, 台, 增, 加}
    """
    s = (text or "").lower()
    tokens = set()
    for tok in re.findall(r"[a-z0-9]{2,}", s):
        tokens.add(tok)
    for ch in s:
        if "一" <= ch <= "鿿":
            tokens.add(ch)
    return tokens


class MemoryStore:
    def __init__(self, directory):
        self.directory = directory
        self.last_path = None
        os.makedirs(directory, exist_ok=True)

    def _path(self, task):
        slug = re.sub(r"[^\w一-鿿]+", "-", task).strip("-")[:30] or "task"
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        return os.path.join(self.directory, f"{slug}-{ts}.json")

    def save(self, task, steps, complete=True):
        mem = {
            "task": task,
            "desc": _first_sentence(task),
            "title": (task or "").strip()[:60],
            "created": datetime.now().isoformat(timespec="seconds"),
            "complete": bool(complete),
            "steps": steps,
        }
        self.last_path = self._path(task)
        with open(self.last_path, "w", encoding="utf-8") as f:
            json.dump(mem, f, ensure_ascii=False, indent=2)
        return mem

    def load_all(self):
        mems = []
        if not os.path.isdir(self.directory):
            return mems
        for fn in sorted(os.listdir(self.directory)):
            if not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.directory, fn), encoding="utf-8") as f:
                    mems.append(json.load(f))
            except Exception:  # noqa: BLE001 坏文件跳过, 不影响其它记忆
                pass
        return mems

    def find_best_match(self, task, min_recall=0.4):
        """按 token 重叠召回率找最相似记忆, 完整记忆加分。

        召回率 = |task∩mem| / |mem|, 分别对记忆的完整任务与核心意图(desc)
        计算后取最大值: 措辞相似或核心意图相同都能命中。
        返回 {**mem, score}, 无命中返回 None。
        """
        t_tokens = fingerprint(task)
        best, best_score = None, 0.0
        for mem in self.load_all():
            recall = 0.0
            for key in ("desc", "task"):
                m_tokens = fingerprint(mem.get(key, ""))
                if not m_tokens:
                    continue
                recall = max(recall, len(t_tokens & m_tokens) / len(m_tokens))
            if recall < min_recall:
                continue
            score = recall + (0.2 if mem.get("complete") else 0)
            if score > best_score:
                best, best_score = mem, score
        if best is None:
            return None
        return {**best, "score": best_score}
