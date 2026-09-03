"""记忆系统: 四类记忆 + milvus-lite 向量存储 + embedding 语义检索 + 时间衰减。

记忆类型:
  web_page      — 网页知识(用途/何时用/如何做)
  user_pref     — 用户偏好(登录/表单/考试等习惯和环境信息)
  task_pattern  — 任务模式(某类任务的标准流程)
  failure_lesson — 失败教训(踩过的坑, 避免重复犯错)

存储: milvus-lite 本地文件 (<directory>/memory.db), 每类一个 collection。
检索: embedding 语义搜索 + URL 精确匹配 + 时间衰减 + 域名加成。
写入: LLM 抽取 → 去重/合并 → 插入。
"""

import os
import re
import time
from urllib.parse import urlsplit, urlunsplit

# 静默 gRPC(milvus-lite)的 INFO 刷屏: 启动时会 fork 子进程, gRPC C-core 打出
# "FD from fork parent still in poll list"(ev_poll_posix) / "skipping fork() handlers"(fork_posix)。
# GRPC_VERBOSITY 只在 gRPC C-core 初始化时读一次, 必须在 import pymilvus 之前设置。
os.environ.setdefault("GRPC_VERBOSITY", "NONE")

from pymilvus import MilvusClient, DataType
from FlagEmbedding import BGEM3FlagModel

# ---------- 常量 ----------

# 时间衰减参数 (decay_rate → 半衰期 ≈ 1/decay_rate 天)
DECAY_RATES = {
    "web_pages": 0.01,        # ~100天: 网页会改版
    "user_prefs": 0.003,      # ~333天: 用户偏好稳定
    "task_patterns": 0.02,    # ~50天: 网站流程常变
    "failure_lessons": 0.002, # ~500天: 教训是长期资产
}

DOMAIN_BOOST = 1.5       # 域名匹配时的分数加成
DEDUP_THRESHOLD = 0.85   # 去重: cosine 相似度阈值
COLLECTIONS = ["web_pages", "user_prefs", "task_patterns", "failure_lessons"]

# 归一化时丢弃的跟踪类查询参数
_TRACKING_KEYS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "spm", "spm_id_from", "_t", "t", "from", "source", "ref", "refer",
}


# ---------- 工具函数 ----------

def normalize_url(url):
    """URL 归一化: 去 fragment、丢跟踪参数, 同页不同 URL 归并。"""
    try:
        parts = urlsplit(url or "")
    except Exception:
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


def extract_url_hints(task):
    """从任务文本提取 URL/域名线索(供精确匹配和域名加成)。"""
    hints = set()
    # 完整 URL
    for url in re.findall(r'https?://[^\s,，。；;"\')\]]+', task):
        hints.add(url)
        try:
            dom = urlsplit(url).netloc
            if dom:
                hints.add(dom)
        except Exception:
            pass
    # 裸域名 (如 huawei.com, baidu.com)
    for dom in re.findall(r'(?:[\w-]+\.)+(?:com|cn|net|org|edu|gov|io|com\.cn|net\.cn)', task):
        hints.add(dom)
    return list(hints)


def _now():
    return int(time.time())


def _domain_from_url(url):
    try:
        return urlsplit(url).netloc
    except Exception:
        return ""


# ---------- 记忆存储 ----------

class MemoryStore:
    """四类记忆的向量存储, 基于 milvus-lite。

    用法:
      store = MemoryStore("memories", embed_model_path="./models/BAAI/bge-m3")
      await store.insert("web_page", {"url": "...", "purpose": "...", ...})
      memories = await store.search("帮我考试", k=5, url_hints=["huawei.com"])
      text = store.render(memories)
    """

    def __init__(self, directory, embed_model_path, dim=1024):
        self.directory = directory
        self.embed_model_path = embed_model_path
        self.dim = dim
        os.makedirs(directory, exist_ok=True)
        self.db_path = os.path.join(directory, "memory.db")
        self.client = MilvusClient(self.db_path)

        # 加载本地 BGE-M3 模型
        print(f"🔄 加载 embedding 模型: {embed_model_path}", flush=True)
        self.embed_model = BGEM3FlagModel(
            model_name_or_path=embed_model_path,
            use_fp16=True
        )
        print(f"✅ Embedding 模型加载完成 (维度: {dim})", flush=True)

        self._ensure_collections()

    # ---------- Collection 管理 ----------

    def _ensure_collections(self):
        """确保 4 个 collection 存在(不存在则创建)并加载到内存。"""
        for name in COLLECTIONS:
            if not self.client.has_collection(name):
                self._create_collection(name)
            self.client.load_collection(name)

    def _create_collection(self, name):
        """创建 collection + 向量索引。"""
        schema = self.client.create_schema(auto_id=True)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dim)

        if name == "web_pages":
            schema.add_field("url", DataType.VARCHAR, max_length=2000)
            schema.add_field("domain", DataType.VARCHAR, max_length=200)
            schema.add_field("title", DataType.VARCHAR, max_length=500)
            schema.add_field("purpose", DataType.VARCHAR, max_length=1000)
            schema.add_field("when_use", DataType.VARCHAR, max_length=1000)
            schema.add_field("how_to", DataType.JSON)
            schema.add_field("visit_count", DataType.INT64)
            schema.add_field("created_at", DataType.INT64)
            schema.add_field("updated_at", DataType.INT64)
        elif name == "user_prefs":
            schema.add_field("category", DataType.VARCHAR, max_length=50)
            schema.add_field("content", DataType.VARCHAR, max_length=1000)
            schema.add_field("related_domains", DataType.JSON)
            schema.add_field("confidence", DataType.FLOAT)
            schema.add_field("created_at", DataType.INT64)
            schema.add_field("updated_at", DataType.INT64)
        elif name == "task_patterns":
            schema.add_field("task_type", DataType.VARCHAR, max_length=50)
            schema.add_field("description", DataType.VARCHAR, max_length=1000)
            schema.add_field("typical_steps", DataType.JSON)
            schema.add_field("related_domains", DataType.JSON)
            schema.add_field("success_count", DataType.INT64)
            schema.add_field("created_at", DataType.INT64)
            schema.add_field("updated_at", DataType.INT64)
        elif name == "failure_lessons":
            schema.add_field("scenario", DataType.VARCHAR, max_length=500)
            schema.add_field("lesson", DataType.VARCHAR, max_length=1000)
            schema.add_field("severity", DataType.VARCHAR, max_length=20)
            schema.add_field("related_domains", DataType.JSON)
            schema.add_field("source_task", DataType.VARCHAR, max_length=500)
            schema.add_field("created_at", DataType.INT64)
            schema.add_field("updated_at", DataType.INT64)

        index_params = self.client.prepare_index_params()
        index_params.add_index(field_name="embedding", index_type="AUTOINDEX", metric_type="COSINE")
        self.client.create_collection(name, schema=schema, index_params=index_params)

    # ---------- Embedding ----------

    def _embed(self, text):
        """生成文本的 embedding 向量。失败返回 None。"""
        if not text or not text.strip():
            return None
        try:
            # 使用本地 BGE-M3 模型
            embeddings = self.embed_model.encode([text])['dense_vecs']
            return embeddings[0].tolist()
        except Exception as e:
            print(f"⚠️ Embedding 失败: {e}", flush=True)
            return None

    def _embed_text_for(self, memory_type, data):
        """根据记忆类型构造 embedding 文本。"""
        if memory_type == "web_page":
            parts = [data.get("purpose", ""), data.get("when_use", "")]
            parts.extend(data.get("how_to") or [])
            return " ".join(p for p in parts if p)
        elif memory_type == "user_pref":
            return data.get("content", "")
        elif memory_type == "task_pattern":
            parts = [data.get("description", "")]
            parts.extend(data.get("typical_steps") or [])
            return " ".join(p for p in parts if p)
        elif memory_type == "failure_lesson":
            return f"{data.get('scenario', '')} {data.get('lesson', '')}"
        return ""

    # ---------- 写入(插入 + 去重合并) ----------

    async def insert(self, memory_type, data):
        """插入一条记忆(先去重; 相似则合并). memory_type: web_page/user_pref/task_pattern/failure_lesson."""
        collection = memory_type + "s"
        if collection not in COLLECTIONS:
            return

        text = self._embed_text_for(memory_type, data)
        emb = self._embed(text)
        if not emb:
            return

        # 去重检查
        existing = self._find_similar(collection, emb, data)
        if existing:
            await self._merge(collection, existing, data, emb)
            return

        # 插入新记录
        now = _now()
        record = {"embedding": emb, "created_at": now, "updated_at": now}

        if collection == "web_pages":
            url = normalize_url(data.get("url", ""))
            record.update({
                "url": url,
                "domain": _domain_from_url(url),
                "title": data.get("title", ""),
                "purpose": data.get("purpose", ""),
                "when_use": data.get("when_use", ""),
                "how_to": data.get("how_to") or [],
                "visit_count": 1,
            })
        elif collection == "user_prefs":
            record.update({
                "category": data.get("category", "general"),
                "content": data.get("content", ""),
                "related_domains": data.get("related_domains") or [],
                "confidence": 1.0,
            })
        elif collection == "task_patterns":
            record.update({
                "task_type": data.get("task_type", ""),
                "description": data.get("description", ""),
                "typical_steps": data.get("typical_steps") or [],
                "related_domains": data.get("related_domains") or [],
                "success_count": 1,
            })
        elif collection == "failure_lessons":
            record.update({
                "scenario": data.get("scenario", ""),
                "lesson": data.get("lesson", ""),
                "severity": data.get("severity", "medium"),
                "related_domains": data.get("related_domains") or [],
                "source_task": data.get("source_task", ""),
            })

        self.client.insert(collection, [record])

    def _output_fields(self, collection):
        """collection 的非 embedding 输出字段."""
        base = ["id", "created_at", "updated_at"]
        if collection == "web_pages":
            return base + ["url", "domain", "title", "purpose", "when_use", "how_to", "visit_count"]
        elif collection == "user_prefs":
            return base + ["category", "content", "related_domains", "confidence"]
        elif collection == "task_patterns":
            return base + ["task_type", "description", "typical_steps", "related_domains", "success_count"]
        elif collection == "failure_lessons":
            return base + ["scenario", "lesson", "severity", "related_domains", "source_task"]
        return base

    def _find_similar(self, collection, emb, data):
        """在 collection 中查找与 emb 相似的记录(去重). 返回 hit 或 None."""
        try:
            results = self.client.search(
                collection,
                data=[emb],
                anns_field="embedding",
                limit=1,
                output_fields=self._output_fields(collection),
            )
        except Exception:
            return None

        if not results or not results[0]:
            return None
        hit = results[0][0]
        if hit["distance"] < DEDUP_THRESHOLD:
            return None

        entity = hit["entity"]
        # 类型特定的额外匹配条件
        if collection == "web_pages":
            if normalize_url(data.get("url", "")) != entity.get("url"):
                return None
        elif collection == "user_prefs":
            if data.get("category", "general") != entity.get("category"):
                return None
        elif collection == "task_patterns":
            if data.get("task_type", "") != entity.get("task_type"):
                return None
        elif collection == "failure_lessons":
            existing_doms = set(entity.get("related_domains") or [])
            new_doms = set(data.get("related_domains") or [])
            if not (existing_doms & new_doms):
                return None
        return hit

    async def _merge(self, collection, existing, data, new_emb):
        """合并新数据到已有记录, 重新生成 embedding."""
        eid = existing["id"]
        entity = existing["entity"]
        now = _now()
        memory_type = collection.rstrip("s")

        if collection == "web_pages":
            merged_how_to = list(entity.get("how_to") or [])
            for h in (data.get("how_to") or []):
                if h not in merged_how_to:
                    merged_how_to.append(h)
            merged_data = {
                "purpose": data.get("purpose") or entity.get("purpose", ""),
                "when_use": data.get("when_use") or entity.get("when_use", ""),
                "how_to": merged_how_to,
            }
            upsert_data = {
                "id": eid,
                "url": entity.get("url"),
                "domain": entity.get("domain"),
                "title": data.get("title") or entity.get("title", ""),
                "visit_count": (entity.get("visit_count") or 0) + 1,
                "created_at": entity.get("created_at", now),
                "updated_at": now,
            }
            upsert_data.update(merged_data)

        elif collection == "user_prefs":
            new_content = data.get("content", "")
            old_content = entity.get("content", "")
            merged_domains = list(set(
                (entity.get("related_domains") or []) + (data.get("related_domains") or [])
            ))
            upsert_data = {
                "id": eid,
                "category": entity.get("category"),
                "content": new_content if len(new_content) > len(old_content) else old_content,
                "related_domains": merged_domains,
                "confidence": (entity.get("confidence") or 1.0) + 1.0,
                "created_at": entity.get("created_at", now),
                "updated_at": now,
            }

        elif collection == "task_patterns":
            merged_steps = list(entity.get("typical_steps") or [])
            for s in (data.get("typical_steps") or []):
                if s not in merged_steps:
                    merged_steps.append(s)
            merged_domains = list(set(
                (entity.get("related_domains") or []) + (data.get("related_domains") or [])
            ))
            upsert_data = {
                "id": eid,
                "task_type": entity.get("task_type"),
                "description": data.get("description") or entity.get("description", ""),
                "typical_steps": merged_steps,
                "related_domains": merged_domains,
                "success_count": (entity.get("success_count") or 0) + 1,
                "created_at": entity.get("created_at", now),
                "updated_at": now,
            }

        elif collection == "failure_lessons":
            severity_order = {"high": 3, "medium": 2, "low": 1}
            new_sev = data.get("severity", "medium")
            old_sev = entity.get("severity", "medium")
            merged_domains = list(set(
                (entity.get("related_domains") or []) + (data.get("related_domains") or [])
            ))
            upsert_data = {
                "id": eid,
                "scenario": data.get("scenario") or entity.get("scenario", ""),
                "lesson": data.get("lesson") or entity.get("lesson", ""),
                "severity": new_sev if severity_order.get(new_sev, 0) > severity_order.get(old_sev, 0) else old_sev,
                "related_domains": merged_domains,
                "source_task": data.get("source_task") or entity.get("source_task", ""),
                "created_at": entity.get("created_at", now),
                "updated_at": now,
            }
        else:
            return

        # 为合并后的内容重新生成 embedding
        merged_text = self._embed_text_for(memory_type, upsert_data)
        merged_emb = self._embed(merged_text)
        upsert_data["embedding"] = merged_emb or new_emb

        self.client.upsert(collection, [upsert_data])

    # ---------- 检索 ----------

    async def search(self, task_text, k=5, url_hints=None):
        """语义检索 + URL 精确匹配 + 时间衰减 + 域名加成 → top-K 记忆列表。

        返回: [{"score", "memory_type", "entity"}, ...]
        """
        query_emb = self._embed(task_text)
        if not query_emb:
            return []

        all_results = []
        seen_web_urls = set()

        # 1. URL 精确匹配(web_pages) — 高优先级
        if url_hints:
            url_matches = self._url_exact_match(url_hints)
            for m in url_matches:
                m["score"] = 10.0
                m["memory_type"] = "web_page"
                seen_web_urls.add(m["entity"].get("url", ""))
            all_results.extend(url_matches)

        # 2. 向量搜索 4 个 collection
        for collection in COLLECTIONS:
            try:
                results = self.client.search(
                    collection,
                    data=[query_emb],
                    anns_field="embedding",
                    limit=10,
                    output_fields=self._output_fields(collection),
                )
            except Exception:
                continue

            if not results or not results[0]:
                continue

            memory_type = collection.rstrip("s")  # web_pages → web_page
            decay_rate = DECAY_RATES[collection]
            now_ts = time.time()

            for hit in results[0]:
                entity = hit["entity"]

                # 跳过已通过 URL 精确匹配的 web_page
                if collection == "web_pages" and entity.get("url") in seen_web_urls:
                    continue

                # 时间衰减
                updated_at = entity.get("updated_at") or entity.get("created_at") or now_ts
                age_days = max(0, (now_ts - updated_at) / 86400)
                time_weight = 1.0 / (1.0 + decay_rate * age_days)
                score = hit["distance"] * time_weight

                # 域名加成
                if url_hints:
                    domains = entity.get("related_domains") or []
                    domain = entity.get("domain", "")
                    if any(h in domains or (domain and h in domain) for h in url_hints):
                        score *= DOMAIN_BOOST

                all_results.append({
                    "score": score,
                    "memory_type": memory_type,
                    "entity": entity,
                })

        # 3. 排序取 top-K
        all_results.sort(key=lambda x: x["score"], reverse=True)
        return all_results[:k]

    def _url_exact_match(self, url_hints, k=5):
        """URL/域名精确匹配 web_pages."""
        results = []
        seen_ids = set()
        for hint in url_hints:
            # 清理特殊字符(防止 filter 注入)
            safe_hint = hint.replace('"', '\\"')
            try:
                hits = self.client.query(
                    "web_pages",
                    filter=f'url like "%{safe_hint}%" or domain like "%{safe_hint}%"',
                    output_fields=self._output_fields("web_pages"),
                    limit=k,
                )
                for h in hits:
                    if h["id"] not in seen_ids:
                        seen_ids.add(h["id"])
                        results.append({
                            "memory_type": "web_page",
                            "entity": h,
                        })
            except Exception:
                pass
        return results[:k]

    # ---------- 渲染 ----------

    def render(self, memories):
        """把命中的记忆渲染成注入上下文的文本."""
        if not memories:
            return ""

        lines = ["【历史记忆】"]

        groups = [
            ("web_page", "📄 相关网页:", self._render_web_page),
            ("user_pref", "👤 用户偏好:", self._render_user_pref),
            ("task_pattern", "📋 任务模式:", self._render_task_pattern),
            ("failure_lesson", "⚠️ 注意(失败教训):", self._render_failure_lesson),
        ]

        for mtype, header, render_fn in groups:
            items = [m for m in memories if m["memory_type"] == mtype]
            if not items:
                continue
            lines.append(f"\n{header}")
            for m in items:
                lines.extend(render_fn(m["entity"]))

        return "\n".join(lines)

    @staticmethod
    def _render_web_page(e):
        out = []
        title = e.get("title", "")
        out.append(f"· {e.get('url', '')}" + (f" ({title})" if title else ""))
        if e.get("purpose"):
            out.append(f"  用途: {e['purpose']}")
        if e.get("when_use"):
            out.append(f"  何时用: {e['when_use']}")
        for h in (e.get("how_to") or [])[:4]:
            out.append(f"  怎么做: {h}")
        return out

    @staticmethod
    def _render_user_pref(e):
        cat = e.get("category", "")
        content = e.get("content", "")
        domains = e.get("related_domains") or []
        domain_str = f" (关联: {', '.join(domains)})" if domains else ""
        return [f"· [{cat}] {content}{domain_str}"]

    @staticmethod
    def _render_task_pattern(e):
        ttype = e.get("task_type", "")
        desc = e.get("description", "")
        steps = e.get("typical_steps") or []
        out = [f"· [{ttype}] {desc}"]
        if steps:
            out.append(f"  流程: {' → '.join(steps[:6])}")
        return out

    @staticmethod
    def _render_failure_lesson(e):
        severity = e.get("severity", "")
        scenario = e.get("scenario", "")
        lesson = e.get("lesson", "")
        return [f"· [{severity}] {scenario}: {lesson}"]

    # ---------- 维护 ----------

    def maintenance(self, max_per_collection=500):
        """清理过期/低质量记忆, 控制 collection 容量."""
        now = time.time()
        for collection in COLLECTIONS:
            decay_rate = DECAY_RATES[collection]
            # 过期阈值: time_weight < 0.1 → age > 9 / decay_rate 天
            max_age_days = 9.0 / decay_rate
            cutoff = now - max_age_days * 86400

            try:
                old_items = self.client.query(
                    collection,
                    filter=f"updated_at < {int(cutoff)}",
                    output_fields=["id", "visit_count", "confidence"],
                )
            except Exception:
                continue

            to_delete = []
            for item in old_items:
                visit = item.get("visit_count") or 0
                conf = item.get("confidence") or 1.0
                if visit <= 1 and conf <= 1.0:
                    to_delete.append(item["id"])

            if to_delete:
                try:
                    self.client.delete(collection, ids=to_delete)
                except Exception:
                    pass
