# web_agent — 一个极简的通用 Browser Agent

用自然语言任务驱动真实浏览器完成**网页数据抓取、表单填写、登录**等操作。

架构核心一句话：**LLM 决定做什么，浏览器后端负责怎么做**。设计细节见 [Agent.md](Agent.md)。

浏览器后端可配置，默认 **ego_lite**（`ego-browser`，任务空间天然继承用户登录态）；也支持 Playwright 驱动系统 Chrome（`BROWSER=chrome`）。

## 特性

- 纯文本页面快照驱动 LLM 决策（无需视觉模型，当前接 DeepSeek）
- 10 个工具：`run_script`（语义定位 + 批执行，主路径）+ `goto / click / type_text / select_option / press_enter / scroll / read_text / ask_human / done`
- **run_script 语义批动作**：LLM 一回合合成一小段连贯操作脚本，元素按可见文本 / placeholder / aria-label 定位（不依赖 [index]，页面跳转/重渲染后依然有效）；找不到目标会自动下滚页面继续找，任一步失败即中断回报由模型补救——大幅减少回合数与 index 编号脆弱性（详情见 Agent.md）
- **人工介入(HITL)**：agent 遇到需要人工判断的歧义点（选哪个项目/功能模块）时调用 `ask_human`，暂停 LLM 循环，人工直接在浏览器里操作，完成后 agent 自动继续
- **登录墙自动接管**：检测到登录页/登录弹窗（URL 命中 login/passport 等，或页面同时出现密码框+登录按钮）时**自动**请求人工登录，Agent 不需要自己猜测账号密码（`tools.detect_login_wall`）
- **四类记忆系统**：任务结束后 LLM 抽取四类记忆（网页知识 / 用户偏好 / 任务模式 / 失败教训），存入 milvus-lite 向量库；下次相似请求时 embedding 语义检索 + 时间衰减 + URL 精确匹配 → 注入上下文，agent 带着经验开工
- 原生 value setter 兼容 React/Vue 受控组件表单
- 登录态 cookie 落盘复用（`storage_state`）
- 零额外依赖，`agent.py` 一个循环搞定

## 环境要求

- Python 3.14+（已在 .venv 验证）
- 依赖见 `requirements.txt`：`playwright`、`openai`、`python-dotenv`、`pymilvus`（milvus-lite 向量库）
- 浏览器：
  - 默认 **ego_lite**（ego-browser）：需先安装 [ego lite](https://lite.ego.app/) 并完成 onboarding（`ego-browser` 命令进入 PATH，通常 `~/.local/bin`）
  - 或 **chrome**（Playwright）：优先用系统 Chrome（`channel="chrome"` 兜底，本机实测最稳）；如需 bundled Chromium 自行 `playwright install chromium`

## 安装

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 配置（.env）

项目根目录 `.env` 提供 LLM 与浏览器后端配置（当前为 DeepSeek，任何 OpenAI 兼容接口都可用）：

```
LLM_API_KEY=sk-xxxx
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat

BROWSER=ego_lite          # 浏览器后端: ego_lite(默认) | chrome
EGO_TASK_SPACE=hisbuddy   # ego_lite 任务空间名(同名复用, 继承登录态)
```

> `main.py` 用 `load_dotenv(override=True)` 加载，`.env` 是唯一事实来源；shell 里残留的失效 key 不会影响运行。
> 换用其它 OpenAI 兼容服务时改 `LLM_BASE_URL` + `LLM_MODEL` 即可。

## 用法

**不传命令行参数** —— 所有配置都是 `main.py` 顶部的常量，改完直接运行即可，方便打断点调试：

```python
# main.py 顶部「任务配置」区，直接改值保存后运行
TASK = "打开 https://example.com 并总结页面内容"
START_URL = None            # 开始任务前先打开该网址
HEADED = True               # 显示浏览器窗口（False 则 headless 后台运行，仅 chrome 生效）
MAX_STEPS = 20              # 最大操作步数
LOGIN_STATE = None          # cookie/登录态文件，存在则复用、结束时保存（仅 chrome）
BROWSER_BACKEND = "ego_lite"  # 浏览器后端：ego_lite(默认) | chrome
EGO_TASK_SPACE = "hisbuddy"   # ego_lite 任务空间名
```

```bash
# 在项目根目录运行（保证读到 .env）
python main.py
```

### 配置项

| 常量 | 默认 | 说明 |
|---|---|---|
| `TASK` | 必填 | 任务描述，自然语言 |
| `START_URL` | `None` | 开始任务前先打开该网址 |
| `HEADED` | `True` | 显示浏览器窗口（`False` 则 headless） |
| `MAX_STEPS` | `20` | 最大操作步数 |
| `LOGIN_STATE` | `None` | cookie/登录态文件，存在则复用、结束时保存（**仅 chrome 后端生效**） |
| `BROWSER_BACKEND` | `"ego_lite"` | 浏览器后端：`"ego_lite"`（默认）\| `"chrome"`（可用环境变量 `BROWSER` 覆盖） |
| `EGO_TASK_SPACE` | `"hisbuddy"` | ego_lite 任务空间名：同名复用已有空间（登录态随空间保留），可用环境变量 `EGO_TASK_SPACE` 覆盖 |
| `ENABLE_MEMORY` | `True` | 启用四类记忆系统（检索注入 + 任务结束 LLM 抽取） |
| `MEMORY_DIR` | `"memories"` | 记忆存储目录（存 `<dir>/memory.db`） |
| `TOP_K` | `5` | 检索注入的记忆条数（跨类型合计） |
| `EXTRACT_MEMORY` | `True` | 任务结束后用 LLM 抽取四类记忆（失败不影响任务） |
| `EMBED_MODEL` | `"./models/BAAI/bge-m3"` | 本地 embedding 模型路径（BGE-M3，离线可用） |

登录态示例（chrome）：首次设 `LOGIN_STATE = "session.json"` 并跑登录任务保存 cookie，之后改 `TASK` 为抓取任务即可自动复用登录态。
（ego_lite 无需此步——任务空间天然继承 ego-browser 的用户登录态。）

## 人工介入与四类记忆系统（MVP 工作流）

适合"步骤固定但中途需要人工判断"的任务（如：在需求平台给某个项目/功能模块增加需求）。

1. **首次运行**：agent 遇到歧义点（找不到/不确定选哪个项目或模块）时调用 `ask_human(question)`，暂停 LLM 循环，并在页面右上角注入浮层面板（问题 + 可选"给 Agent 的提示" + **完成按钮**）。
2. **人工介入**：直接在（有头）浏览器里操作——点项目、选模块、填内容。期间 agent 通过注入页面的 JS 把人工的点击/输入/下拉/回车/跳转**录制成语义步骤**。
3. **继续**：点"✅ 操作完成"（或 `Ctrl+Shift+Enter`、终端输入 `continue`）后，agent 基于最新页面状态继续完成剩余操作。
4. **沉淀四类记忆**：任务结束时，agent 用一次 LLM 调用从本次任务中提取四类记忆——网页知识（这个页面是什么/怎么用）、用户偏好（登录习惯/表单偏好）、任务模式（这类任务的标准流程）、失败教训（踩过的坑），写入 `MEMORY_DIR/memory.db`（milvus-lite 向量库）。写入前自动去重合并。
5. **下次开工带知识**：新请求进来先做 embedding 语义检索 + URL 精确匹配 + 时间衰减 → 取 top-K 相关记忆 → 渲染成【历史记忆】注入上下文（如"点选选项即作答、答对 5 题即完成"、"登录后 session 有效期短"），agent 基于实时快照照常执行。

> 三种结束人工介入的方式：页面上的完成按钮 / 页面内 `Ctrl+Shift+Enter` / 终端输入 `continue` 回车。

## 本地冒烟与端到端测试

```bash
# 纯本地验证（无需 LLM key）：HITL 录制 / 记忆检索注入 / 结束机制 / 选项启发式
./.venv/bin/python tests/smoke_test.py

# 端到端（需要 .env 的 LLM_API_KEY，真实调 DeepSeek）：人工介入 → 四类记忆抽取 → 相似任务带知识执行
./.venv/bin/python tests/e2e_llm.py
```

## 运行日志

每一步的 LLM 决策会打印，方便跟踪失败点：

```
浏览器已启动: ego_lite task_space=hisbuddy   # BROWSER=chrome 时为: chromium channel=chrome
[STEP 0] goto({'url': 'https://example.com'})
[STEP 1] done({'answer': '...'})

===== 最终结果 =====
...
```

## 冒烟验证

```python
# main.py 顶部配置:
TASK = "打开 https://example.com 并总结页面内容"
MAX_STEPS = 10
```
```bash
python main.py
# 期望: 浏览器启动 → goto → done → 一段页面总结
```

```python
# main.py 顶部配置:
TASK = "去 https://www.bing.com 搜索 python 并把第一条结果标题告诉我"
MAX_STEPS = 12
```
```bash
python main.py
# 期望: type_text → press_enter → 答出第一条结果
```

## 扩展

加新工具只需改 `tools.py`（注册 schema + 实现 `_do_xxx`），`agent.py` 不用动。详见 [Agent.md](Agent.md#如何扩展一个新工具)。
