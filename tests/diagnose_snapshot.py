"""快照诊断脚本: 打开指定网址, 打印 snapshot_all 原始信息 + render_observation 渲染结果。

用途:
- 排查某页面可交互元素是否被收集(例如考试/问卷的 <li> 选项有没有进快照)。
- 查看多页面(主页面 + 弹窗/新标签页)各自的快照与全局编号。

用法:
    ./.venv/bin/python tests/diagnose_snapshot.py [url] [--headed]
    url      可选, 默认 https://mnks.jxedt.com/ckm1/mnks/
    --headed 有头模式(默认 headless), 方便边看边查

输出:
    - snapshot_all() 的 page_map(全局元素编号 → 页面)与 all_data(每个页面的
      url/title/meta/可交互元素明细/页面文本)
    - render_observation([(页面标签, data), ...]) 的最终渲染文本
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from browser import Browser, render_observation  # noqa: E402

DEFAULT_URL = "https://books.toscrape.com/catalogue/mesaerion-the-best-science-fiction-stories-1800-1849_983/index.html"


def _fmt_el(m):
    attr = " ".join(f'{k}="{v}"' for k, v in m["attrs"].items())
    return f"<{m['tag']}" + (f" {attr}" if attr else "") + f">{m['text']}</{m['tag']}>"


async def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    url = args[0] if args else DEFAULT_URL
    headed = "--headed" in sys.argv

    browser = Browser(headless=not headed)
    await browser.start()
    print(f"浏览器启动: {browser.launched_via} (headed={headed})", flush=True)
    try:
        print(f"打开: {url}", flush=True)
        await browser.page.goto(url, wait_until="domcontentloaded", timeout=30000)
        await browser.page.wait_for_timeout(3000)  # 等 JS 渲染/题目加载

        page_map, all_data = await browser.snapshot_all()
        print(f"\n===== snapshot_all: {len(all_data)} 个页面 =====", flush=True)

        labeled = []
        for pi, (p, data, handle) in enumerate(all_data):
            title = f"页面{pi}" + ("(主)" if p is browser.page else "")
            labeled.append((title, data))
            print(f"\n--- {title}: {p.url} ---", flush=True)
            print(f"title = {data.get('title')!r}", flush=True)
            print(f"元素数 = {len(data.get('meta', []))}", flush=True)
            print("meta 明细:", flush=True)
            for i, m in enumerate(data.get("meta", [])):
                print(f"  [{i}] {_fmt_el(m)}", flush=True)
            print(f"页面文本(前 300 字符): {data.get('text', '')[:300]!r}", flush=True)

        print(f"\npage_map(全局元素编号 → 页面):", flush=True)
        for idx, p in sorted(page_map.items()):
            print(f"  [{idx}] -> {p.url[:100]}", flush=True)

        rendered = render_observation(labeled)
        print(f"\n===== render_observation 渲染结果({len(rendered)} 字符) =====", flush=True)
        print(rendered[:6000], flush=True)
        if len(rendered) > 6000:
            print(f"\n...(已截断, 共 {len(rendered)} 字符)", flush=True)
    finally:
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
