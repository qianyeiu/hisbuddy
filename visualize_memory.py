"""记忆可视化 - 基于 Streamlit + pyvis 的交互式记忆浏览器。

连接 Milvus 读取四类记忆 collection, 展示交互式图谱与详情。

启动: streamlit run visualize_memory.py
依赖: pip install streamlit pyvis plotly pymilvus
"""

import json
import os
import tempfile
from collections import Counter
from datetime import datetime

import streamlit as st
from pyvis.network import Network
import plotly.express as px

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HISBuddy 记忆可视化",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

MEM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memories")
DB_PATH = os.path.join(MEM_DIR, "memory.db")

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def ts_to_str(ts) -> str:
    """Unix 时间戳 → 可读字符串。"""
    if not ts:
        return "未知"
    try:
        return datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return str(ts)


def _ago(ts) -> str:
    """Unix 时间戳 → 'X 天前' 格式。"""
    if not ts:
        return "未知"
    try:
        d = datetime.fromtimestamp(int(ts))
        delta = datetime.now() - d
        if delta.days > 0:
            return f"{delta.days} 天前"
        h = delta.seconds // 3600
        return f"{h} 小时前" if h > 0 else "刚刚"
    except Exception:
        return str(ts)


# 域名 → 颜色
_DOMAIN_COLORS: dict[str, str] = {}
_PALETTE = [
    "#6366f1", "#ec4899", "#f59e0b", "#10b981", "#3b82f6",
    "#8b5cf6", "#ef4444", "#14b8a6", "#f97316", "#06b6d4",
    "#84cc16", "#a855f7", "#e11d48", "#0ea5e9", "#d946ef",
]
_CIDX = 0


def _color(domain: str) -> str:
    global _CIDX
    if domain not in _DOMAIN_COLORS:
        _DOMAIN_COLORS[domain] = _PALETTE[_CIDX % len(_PALETTE)]
        _CIDX += 1
    return _DOMAIN_COLORS[domain]


def _parse_json(val):
    """Milvus JSON 字段可能是 str 或 dict/list。"""
    if val is None:
        return []
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return []
    return val


# ---------------------------------------------------------------------------
# Milvus 查询 (不加载 embedding 模型)
# ---------------------------------------------------------------------------

def get_client():
    try:
        from pymilvus import MilvusClient
        if not os.path.exists(DB_PATH):
            return None
        return MilvusClient(DB_PATH)
    except Exception:
        return None


def query_all(collection: str, output_fields: list, limit: int = 500) -> list[dict]:
    client = get_client()
    if client is None:
        return []
    try:
        if not client.has_collection(collection):
            return []
        client.load_collection(collection)
        res = client.query(
            collection_name=collection,
            filter="",
            output_fields=output_fields,
            limit=limit,
        )
        return res or []
    except Exception as e:
        st.warning(f"查询 {collection} 失败: {e}")
        return []


def delete_memory(collection: str, record_id) -> bool:
    """删除指定 collection 中的一条记录。"""
    client = get_client()
    if client is None:
        return False
    try:
        client.load_collection(collection)
        client.delete(collection_name=collection, ids=[record_id])
        return True
    except Exception as e:
        st.error(f"删除失败: {e}")
        return False


def load_web_pages() -> list[dict]:
    return query_all("web_pages", [
        "id", "url", "domain", "title", "purpose", "when_use",
        "how_to", "visit_count", "created_at", "updated_at",
    ])


def load_user_prefs() -> list[dict]:
    return query_all("user_prefs", [
        "id", "category", "content", "related_domains",
        "confidence", "created_at", "updated_at",
    ])


def load_task_patterns() -> list[dict]:
    return query_all("task_patterns", [
        "id", "task_type", "description", "typical_steps",
        "related_domains", "success_count", "created_at", "updated_at",
    ])


def load_failure_lessons() -> list[dict]:
    return query_all("failure_lessons", [
        "id", "scenario", "lesson", "severity",
        "related_domains", "source_task", "created_at", "updated_at",
    ])


# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------

def sidebar(counts: dict):
    with st.sidebar:
        st.title("🧠 HISBuddy")
        st.markdown("### 记忆总览")

        if counts is None:
            st.error("无法连接 Milvus 数据库")
            st.caption(f"路径: `{DB_PATH}`")
            return

        labels = {
            "web_pages": ("📄", "网页知识"),
            "user_prefs": ("👤", "用户偏好"),
            "task_patterns": ("📋", "任务模式"),
            "failure_lessons": ("⚠️", "失败教训"),
        }
        for col, (icon, name) in labels.items():
            c = counts.get(col, 0)
            st.markdown(f"{icon} **{name}:** {c} 条")

        total = sum(counts.values())
        st.markdown(f"\n**总计:** {total} 条记忆")

        # 域名分布
        if counts.get("web_pages", 0) > 0:
            st.markdown("---")
            st.markdown("### 域名分布")
            pages = load_web_pages()
            dc = Counter(p.get("domain", "未知") for p in pages)
            for d, c in dc.most_common():
                clr = _color(d)
                st.markdown(
                    f'<span style="display:inline-block;width:10px;height:10px;'
                    f'background:{clr};border-radius:50%;margin-right:6px"></span>'
                    f'{d} &nbsp;<b>({c})</b>',
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# 交互式图谱 (pyvis) — 网页知识
# ---------------------------------------------------------------------------

def render_graph(pages: list[dict]):
    if not pages:
        st.info("暂无网页知识数据")
        return

    net = Network(
        height="620px", width="100%",
        bgcolor="#0e1117", font_color="#e0e0e0",
        directed=False, select_menu=True,
    )
    net.barnes_hut(
        gravity=-5000, central_gravity=0.3,
        spring_length=180, spring_strength=0.02,
        damping=0.09,
    )

    # 添加「域名」枢纽节点
    domains = {p.get("domain", "未知") for p in pages if p.get("domain")}
    for d in domains:
        clr = _color(d)
        net.add_node(
            f"domain:{d}", label=d, title=f"域名: {d}",
            color={"background": clr, "border": "#fff", "highlight": {"background": clr, "border": "#fff"}},
            size=30, shape="diamond",
            font={"size": 15, "face": "Microsoft YaHei", "color": "#fff"},
            borderWidth=3, shadow={"enabled": True, "color": clr, "size": 15},
        )

    # 添加页面节点
    for p in pages:
        url = p.get("url", "")
        title = p.get("title", "") or url
        domain = p.get("domain", "未知")
        purpose = p.get("purpose", "")
        when_use = p.get("when_use", "")
        vc = p.get("visit_count", 0)
        clr = _color(domain)
        size = 14 + min(int(vc) * 3, 22)

        how_to = _parse_json(p.get("how_to"))
        how_html = ""
        if how_to:
            how_html = "<br><b>操作步骤:</b>"
            for h in how_to[:4]:
                how_html += f"<br>&nbsp;&nbsp;• {h}"

        tip = (
            f"<div style='font-family:Microsoft YaHei;max-width:420px'>"
            f"<b style='font-size:13px'>{title}</b><br>"
            f"<span style='color:#aaa;font-size:11px'>{url}</span><br><br>"
            f"<b>用途:</b> {purpose}<br>"
            f"<b>何时用:</b> {when_use}<br>"
            f"<b>访问:</b> {vc} 次 &nbsp; "
            f"<b>创建:</b> {_ago(p.get('created_at'))} &nbsp; "
            f"<b>更新:</b> {_ago(p.get('updated_at'))}"
            f"{how_html}</div>"
        )

        short = title[:25] if title else url.split("/")[-1][:25]
        net.add_node(
            url, label=short, title=tip,
            color={"background": clr, "border": clr, "highlight": {"background": clr, "border": "#fff"}},
            size=size, shape="dot",
            font={"size": 11, "face": "Microsoft YaHei", "color": "#ccc"},
            borderWidth=2, shadow={"enabled": True, "color": clr, "size": 8},
        )

    # 页面 → 域名 边
    for p in pages:
        url = p.get("url", "")
        domain = p.get("domain", "未知")
        if domain in domains:
            net.add_edge(
                url, f"domain:{domain}",
                width=1.5,
                color={"color": _color(domain), "opacity": 0.35},
                smooth={"type": "cubicBezier", "forceDirection": 0.5, "roundness": 0.3},
            )

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    tmp.close()
    net.save_graph(tmp.name)
    html = open(tmp.name, "r", encoding="utf-8", errors="ignore").read()
    os.unlink(tmp.name)
    st.components.v1.html(html, height=630, scrolling=False)


# ---------------------------------------------------------------------------
# 统计图表
# ---------------------------------------------------------------------------

def render_charts(pages, prefs, patterns, lessons):
    st.markdown("## 📊 统计分析")
    c1, c2, c3 = st.columns(3)

    with c1:
        if pages:
            dc = Counter(p.get("domain", "未知") for p in pages)
            fig = px.pie(
                values=list(dc.values()), names=list(dc.keys()),
                title="网页知识 · 域名分布", hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig.update_traces(textinfo="label+value")
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white", size=12), margin=dict(t=50, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("**网页知识** · 暂无数据")

    with c2:
        if patterns:
            tc = Counter(p.get("task_type", "未知") for p in patterns)
            fig = px.pie(
                values=list(tc.values()), names=list(tc.keys()),
                title="任务模式 · 类型分布", hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            fig.update_traces(textinfo="label+value")
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white", size=12), margin=dict(t=50, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("**任务模式** · 暂无数据")

    with c3:
        if lessons:
            sc = Counter(l.get("severity", "未知") for l in lessons)
            colors = {"high": "#ef4444", "medium": "#f59e0b", "low": "#10b981"}
            fig = px.pie(
                values=list(sc.values()), names=list(sc.keys()),
                title="失败教训 · 严重程度", hole=0.45,
                color=list(sc.keys()),
                color_discrete_map=colors,
            )
            fig.update_traces(textinfo="label+value")
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white", size=12), margin=dict(t=50, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("**失败教训** · 暂无数据")

    # 访问次数 Top10
    if pages:
        st.markdown("### 🏆 访问次数 Top 10")
        top = sorted(pages, key=lambda p: p.get("visit_count", 0), reverse=True)[:10]
        labels = [p.get("title") or p.get("url", "")[:30] for p in top]
        vals = [p.get("visit_count", 0) for p in top]
        fig = px.bar(
            x=vals, y=labels, orientation="h",
            color=vals, color_continuous_scale="Viridis",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white", size=12),
            yaxis={"autorange": "reversed"}, showlegend=False,
            margin=dict(t=20, b=20), xaxis_title="访问次数",
        )
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# 删除确认 UI
# ---------------------------------------------------------------------------

def render_delete_button(collection: str, record_id, label: str) -> bool:
    """渲染删除按钮，二次确认后执行删除。返回 True 表示已删除。"""
    confirm_key = f"confirm_del_{collection}_{record_id}"
    btn_key = f"btn_del_{collection}_{record_id}"

    if st.session_state.get(confirm_key):
        c1, c2, _ = st.columns([1, 1, 4])
        with c1:
            if st.button("确认删除", key=btn_key, type="primary", use_container_width=True):
                ok = delete_memory(collection, record_id)
                st.session_state[confirm_key] = False
                if ok:
                    st.cache_data.clear()
                    st.success(f"已删除: {label}")
                    st.rerun()
                return True
        with c2:
            if st.button("取消", key=f"cancel_{collection}_{record_id}", use_container_width=True):
                st.session_state[confirm_key] = False
                st.rerun()
    else:
        if st.button(
            "🗑 删除", key=f"del_{collection}_{record_id}",
            type="secondary", use_container_width=True,
        ):
            st.session_state[confirm_key] = True
            st.rerun()
    return False


# ---------------------------------------------------------------------------
# 各 Collection 详情
# ---------------------------------------------------------------------------

def render_web_pages(pages: list[dict]):
    st.markdown("## 📄 网页知识")
    if not pages:
        st.info("暂无数据")
        return

    # 按域名分组
    by_domain: dict[str, list] = {}
    for p in pages:
        by_domain.setdefault(p.get("domain", "未知"), []).append(p)

    for domain, dns in sorted(by_domain.items()):
        clr = _color(domain)
        st.markdown(
            f'<h3 style="border-left:4px solid {clr};padding:4px 0 4px 14px;'
            f'margin-top:20px">{domain} ({len(dns)})</h3>',
            unsafe_allow_html=True,
        )
        for p in dns:
            title = p.get("title") or p.get("url", "")
            pid = p.get("id")
            with st.expander(f"🌐 {title}", expanded=False):
                c1, c2 = st.columns([3, 1])
                with c1:
                    st.markdown(f"**URL:** `{p.get('url', '')}`")
                    if p.get("purpose"):
                        st.markdown(f"**用途:** {p['purpose']}")
                    if p.get("when_use"):
                        st.markdown(f"**何时使用:** {p['when_use']}")
                    how_to = _parse_json(p.get("how_to"))
                    if how_to:
                        st.markdown("**操作步骤:**")
                        for i, s in enumerate(how_to, 1):
                            st.markdown(f"{i}. {s}")
                with c2:
                    st.metric("访问次数", p.get("visit_count", 0))
                    st.caption(f"创建: {_ago(p.get('created_at'))}")
                    st.caption(f"更新: {_ago(p.get('updated_at'))}")
                if pid is not None:
                    render_delete_button("web_pages", pid, title)


def render_user_prefs(prefs: list[dict]):
    st.markdown("## 👤 用户偏好")
    if not prefs:
        st.info("暂无数据")
        return

    # 按 category 分组
    by_cat: dict[str, list] = {}
    for p in prefs:
        by_cat.setdefault(p.get("category", "通用"), []).append(p)

    for cat, items in sorted(by_cat.items()):
        with st.expander(f"📂 {cat} ({len(items)} 条)", expanded=True):
            for p in items:
                domains = _parse_json(p.get("related_domains"))
                conf = p.get("confidence", 1.0)
                pid = p.get("id")
                content = p.get("content", "")
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(content)
                    if domains:
                        st.caption(f"关联域名: {', '.join(domains)}")
                with col2:
                    st.metric("置信度", f"{conf:.1f}")
                st.caption(f"创建: {_ago(p.get('created_at'))} · 更新: {_ago(p.get('updated_at'))}")
                if pid is not None:
                    render_delete_button("user_prefs", pid, content[:30])
                st.divider()


def render_task_patterns(patterns: list[dict]):
    st.markdown("## 📋 任务模式")
    if not patterns:
        st.info("暂无数据")
        return

    for p in patterns:
        ttype = p.get("task_type", "未知")
        desc = p.get("description", "")
        pid = p.get("id")
        steps = _parse_json(p.get("typical_steps"))
        domains = _parse_json(p.get("related_domains"))
        success = p.get("success_count", 0)

        with st.expander(f"🔧 [{ttype}] {desc}", expanded=False):
            pid = p.get("id")
            if steps:
                st.markdown("**标准流程:**")
                for i, s in enumerate(steps, 1):
                    st.markdown(f"{i}. {s}")
            if domains:
                st.markdown(f"**关联域名:** {', '.join(domains)}")
            c1, c2 = st.columns(2)
            c1.metric("成功次数", success)
            c2.metric("创建", _ago(p.get("created_at")))
            st.caption(f"更新: {_ago(p.get('updated_at'))}")
            if pid is not None:
                render_delete_button("task_patterns", pid, desc[:30])


def render_failure_lessons(lessons: list[dict]):
    st.markdown("## ⚠️ 失败教训")
    if not lessons:
        st.info("暂无数据")
        return

    sev_order = {"high": 0, "medium": 1, "low": 2}
    lessons_sorted = sorted(lessons, key=lambda l: sev_order.get(l.get("severity", "low"), 3))

    for l in lessons_sorted:
        sev = l.get("severity", "medium")
        sev_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(sev, "⚪")
        scenario = l.get("scenario", "")
        lesson_text = l.get("lesson", "")
        lid = l.get("id")
        domains = _parse_json(l.get("related_domains"))
        source = l.get("source_task", "")

        with st.expander(f"{sev_icon} [{sev.upper()}] {scenario}", expanded=False):
            st.markdown(f"**教训:** {lesson_text}")
            if source:
                st.markdown(f"**来源任务:** {source}")
            if domains:
                st.markdown(f"**关联域名:** {', '.join(domains)}")
            st.caption(f"创建: {_ago(l.get('created_at'))} · 更新: {_ago(l.get('updated_at'))}")
            if lid is not None:
                render_delete_button("failure_lessons", lid, scenario[:30])


# ---------------------------------------------------------------------------
# 主界面
# ---------------------------------------------------------------------------

def main():
    st.title("🧠 HISBuddy 记忆可视化")
    st.caption("交互式记忆浏览器 — 查看 Agent 积累的四类记忆")
    st.markdown("---")

    # 加载数据
    with st.spinner("正在连接 Milvus 数据库..."):
        pages = load_web_pages()
        prefs = load_user_prefs()
        patterns = load_task_patterns()
        lessons = load_failure_lessons()

    counts = {
        "web_pages": len(pages),
        "user_prefs": len(prefs),
        "task_patterns": len(patterns),
        "failure_lessons": len(lessons),
    }

    # 检查是否有任何数据
    if all(v == 0 for v in counts.values()) and get_client() is None:
        st.error("无法连接到 Milvus 数据库")
        st.caption(f"数据库路径: `{DB_PATH}`")
        st.info("请先运行 Agent 任务以生成记忆数据")
        return

    sidebar(counts)

    # 图谱
    st.markdown("## 🕸️ 网页知识图谱")
    st.caption("拖拽节点调整布局 · 滚轮缩放 · 悬停查看详情 · 菱形节点为域名枢纽")
    render_graph(pages)

    # 统计
    render_charts(pages, prefs, patterns, lessons)

    # Tab 展示各 collection 详情
    st.markdown("---")
    st.markdown("## 📚 记忆详情")

    tab1, tab2, tab3, tab4 = st.tabs([
        f"📄 网页知识 ({counts['web_pages']})",
        f"👤 用户偏好 ({counts['user_prefs']})",
        f"📋 任务模式 ({counts['task_patterns']})",
        f"⚠️ 失败教训 ({counts['failure_lessons']})",
    ])

    with tab1:
        render_web_pages(pages)
    with tab2:
        render_user_prefs(prefs)
    with tab3:
        render_task_patterns(patterns)
    with tab4:
        render_failure_lessons(lessons)


if __name__ == "__main__":
    main()
