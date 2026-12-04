# AgentExp

[English](README.md) | **简体中文**

**面向大语言模型智能体的经验库，让任务轨迹沉淀为经验。**

智能体在一次任务中解决了问题，下次遇到同类问题时，仍可能重复同样的排查过程。AgentExp 从任务轨迹中形成经验，将其存入带类型的属性图，并在适用时根据当前情境为智能体提供决策指导。随着新证据积累，经验库也会持续更新。

AgentExp 是综述[《From Trajectories to Experience: A Survey of Experience-Driven LLM Agents》](https://www.preprints.org/manuscript/202610.0937)的参考实现，另有[相关论文列表](https://github.com/xiaohuiyan/awesome-experience-driven-agents)。库的数据模型和模块划分沿用综述中的框架，也可用于实验和比较综述讨论的机制。

> 当前为预发布版本 `0.1.0.dev0`，API 在 0.1 正式发布前可能调整。

## 安装

```bash
pip install agentexp            # 核心功能使用嵌入式 SQLite 图存储，无需外部服务
pip install "agentexp[all]"     # 包含 Anthropic、OpenAI 兼容接口和 MCP 集成
```

需要 Python 3.11 或更高版本。

## 快速上手

```python
from agentexp import Context, ExperienceLibrary, Step

lib = ExperienceLibrary.open("exp.db")

# 1. 形成经验，从已完成的轨迹中提取候选经验。
lib.form(trajectory)            # 接收 Trajectory，也可用 Trajectory.from_openai_messages(...) 构建

# 2. 维护经验，决定纳入、合并、修订或退役哪些经验。
lib.maintain()

# 3. 利用经验，为当前决策提供情境化指导，可能没有适用结果。
guidance = lib.utilize(
    "Make the failing tests pass",
    history=[Step(action="run: pytest", error="ModuleNotFoundError: No module named 'yaml'")],
    context=Context(permissions=["read_env"]),
)
prompt_block = guidance.render()   # 放入智能体的上下文

# 4. 反馈智能体实际采纳了哪些经验，以及任务结果。
lib.record_outcome(guidance.usage_id, outcome="success", applied=guidance.unit_ids()[:1])
```

[`examples/01_quickstart.py`](examples/01_quickstart.py) 可离线运行，完整演示综述中的示例。示例里智能体只有读取环境的权限，因此只会收到诊断指导。

接入智能体执行循环时，`Episode` 会记录各步操作，把经验查询与任务结果关联起来，并在闭环模式下于任务结束时形成和维护经验。

```python
with lib.episode(task, context, mode="closed_loop") as ep:   # 也可用 mode="frozen"
    g = ep.maybe_consult()                 # 在任务开始、出错后、陷入循环或执行 rm -rf 等操作前触发
    ...                                    # 运行智能体，每一步调用 ep.record(Step(...))
    # g = ep.revise(g, "...")              # 如观察到指导不适用，可按预算请求修订
    ep.mark_applied(g.unit_ids())          # 标记实际采纳的经验
    ep.finish("success")
```

## 核心概念

一个**经验单元**表示为 `E = <g, c, e, r>`。

| 维度 | 字段 | 回答的问题 |
|---|---|---|
| 指导 `g` | `guidance` | 智能体应该做什么、避免什么、检查什么或参考什么？ |
| 适用条件 `c` | `conditions` | 经验何时适用？带有 `tool:`、`permission:`、`fact:` 或 `executor:` 前缀的条件会自动检查。 |
| 执行证据 `e` | `evidence` | 哪些轨迹片段支持这条经验，哪些提供反证？ |
| 可靠性评估 `r` | `reliability` | 证据的支持力度有多强，还存在哪些不确定性？ |

指导可以是**先例**（可参考的轨迹片段）、**经验教训**（带适用条件的陈述）或**操作流程**（可复用的步骤或代码）。可靠性记录在经验单元中。经验的**效用**指它对特定执行器能带来多少收益，通过使用记录单独估计。

经验的生命周期包含四项功能。

| 功能 | 模块 | 调用方式与职责 |
|---|---|---|
| 形成 | [`agentexp.formation`](src/agentexp/formation/README.md) | `lib.form()` 提出候选经验，支持先例、纠错、流程、反思、对比和泛化等提取方式；`lib.learn_from_document()` 从文章或论文中学习经验。 |
| 组织 | [`agentexp.organization`](src/agentexp/organization/README.md) | 自动维护索引键和带类型的关系。 |
| 利用 | [`agentexp.utilization`](src/agentexp/utilization/README.md) | `lib.utilize()` 负责触发、筛选、适配和应用。 |
| 维护 | [`agentexp.maintenance`](src/agentexp/maintenance/README.md) | `lib.maintain()` 负责纳入、合并、修订和退役。 |

支撑模块：[`store`](src/agentexp/store/README.md)（图存储）、[`llm`](src/agentexp/llm/README.md)（模型与向量嵌入）、[`io`](src/agentexp/io/README.md)（对话记录、文档、技能和经验包）、[`integrations`](src/agentexp/integrations/README.md)（MCP 服务）、[`search`](src/agentexp/search/README.md)（网页搜索）、[`evaluation`](src/agentexp/evaluation/README.md)（综述第 7 节的评估）和 [`web`](src/agentexp/web/README.md)（Web UI）。各模块的 README 说明其职责，并指向 [docs/design.md](docs/design.md) 中对应的章节。

### 经验库的行为约定

- **形成候选经验。** 新经验经维护流程审核纳入后，才会成为正式经验。
- **记录经验的使用过程。** 每次查询都会记录哪些经验被检索、选中、提供给智能体，以及智能体反馈实际采纳了哪些经验。效用只根据有结果反馈的采纳记录估计。
- **按当前情境适配。** 适配结果用于当前决策。要把本轮任务中的纠正转化为可复用经验，需经过形成和维护流程。
- **核验适用条件。** 如果当前情境与某项必要条件冲突，例如只读环境下的安装流程，该经验会被排除。尚无法判定的条件会交由智能体核查，也可以由模型判断。
- **维护操作可追踪、可回滚。** 可以用 `dry_run=True` 预览维护计划。维护会记录每项决策的依据，例如支持证据、配对比较或对整个经验库的测试，并为经验单元保留可回滚的版本。人工编写的技能会保留原文。

### 模型筛选、情境适配和提醒

检索先找出与请求相关的候选经验。配置 `Judge` 后，模型通过一次调用判断哪些候选经验满足当前请求的适用条件，并针对当前情境改写选中的经验。改写可以省略无关内容、把抽象指代对应到请求中的具体对象，并调整内容顺序，信息以原经验为准。候选项均不适用或模型调用失败时，返回空指导。

```python
from agentexp.llm.anthropic import AnthropicLLM
from agentexp.utilization import Judge

lib = ExperienceLibrary.open(
    "exp.db",
    selector_options={"judge": Judge(AnthropicLLM(), limit=3), "max_units": 8},
)
guidance = lib.utilize(task, history, context, subgoal="resolve the yaml parse error")
system_block = guidance.render()          # 在开始执行前放入上下文一次
tail = guidance.render_reminders()        # 附加到后续每次请求的末尾
```

检索优先考虑当前子目标和已观察到的症状。同一任务各次查询共用的任务描述按一半权重计入。筛选会剔除低于 `min_relevance` 的结果，并在积累足够多执行记录后按各执行器的观测收益排序，交付时去除措辞完全重复的条目。交付受 `max_units` 和 `max_chars` 预算约束：默认只有排名第一的经验附带决策推理（“How to decide”，`reasoning_units=1`；设为 `None` 则全部附带），其余经验以精简形式交付，只保留指令和分析，这样预算可以覆盖任务涉及的其他情境。完整内容放不下的经验会先精简，仍放不下才跳过。经验单元可以设置 `reminder`，提醒智能体在后续各轮继续遵循某项要求。使用事件会记录提供给智能体的经验版本，以及适配或精简后智能体实际读到的文本。默认使用中文生成和评审经验；如需英文，可在 `ExperienceLibrary.open()` 中传入 `language="en"`。

`lib.assess(queries=held_out)`（或 `agentexp assess --queries held_out.jsonl`）从三个角度评估经验质量，结果并列给出：结构诊断（过长的经验、与来源案例或留出查询绑定的经验、没有任何查询能检索到的经验）；模型评审（`review="missing"`：为每条经验给出 1-5 分和反馈，评审结果与经验单元分开存储）；以及对照你事先声明的参照（`reference=`）做的综述 §7.2 审计。评估不会修改任何经验单元。经验一直未被检索到时，应检查它的索引键，而不是让它退役。

### 项目

项目把在同一处（一个代码仓库、一个服务）完成的工作和从中学到的经验归在一起。在项目中产生的轨迹，以及由它形成的经验单元，都带有项目 id；不属于任何项目的经验称为*通用经验*。在项目中查询时，先排该项目的经验，再排通用经验，最后是其他项目的经验（`scope_weights`，默认 1.0 / 0.85 / 0.6）。项目只影响排序，不会排除任何经验。

```python
api = lib.create_project("billing-api", description="the billing service")
guidance = lib.utilize(task, history, Context(project=api.id))
lib.set_project(unit_id, None)      # 把经验改为通用经验（有版本记录，可回滚）
```

### 从文档中学习

`lib.learn_from_document(read_file("paper.pdf"), focus="a coding agent")`（`read_file` 在 `agentexp.io.documents` 中；命令行用 `agentexp read`）让模型分段阅读文章或论文，只保留智能体能据此行动的指导。每条经验都要引用来源段落，并逐字摘录其中一句；摘录不在引用段落中的候选会被拒绝。这些经验以候选状态进入经验库，并标记为尚未在执行中验证。

## 图存储

轨迹、经验单元及其关系存储在同一张带类型的属性图中，并记录各项的建立依据（`observed`、`llm_judged`、`similarity` 或 `declared`）。

- `derived_from`（经验单元 → 来源轨迹）、`implemented_by`（经验教训 → 操作流程）
- `fixed_by`（失败 → 已观察到的纠正措施）、`contradicts`、`similar_to`
- `part_of`、`specializes`、`variant_of`
- `requires`、`alternative_to`、`conflicts_with`、`followed_by`
- `merged_into`、`supersedes`

检索针对任务描述、适用条件、观测到的错误特征和指导等索引键，结合全文检索（FTS5）和向量检索，并沿 `fixed_by`、`requires`、`implemented_by` 和 `alternative_to` 扩展结果，使匹配到的失败记录能带出相应的纠正措施或替代方案。指定 `--relate`（`MaintenancePolicy(judge_relations=True)`）时，维护流程还会让模型判断新纳入单元与已有单元之间的关系。默认后端使用单个 SQLite 文件，其他后端可实现 `GraphStore` 协议。

## 大语言模型和向量嵌入

经验形成可以离线运行，通过启发式规则提取先例、从错误及修复中提炼教训，并保留操作步骤。接入大语言模型后，还可以通过反思、对比和泛化形成经验，生成参数化流程，借助模型适配经验，并修订实际使用中失效的经验单元。

```python
from agentexp.llm.anthropic import AnthropicLLM            # pip install "agentexp[anthropic]"
from agentexp.llm.openai_compat import OpenAICompatLLM, OpenAICompatEmbedder

lib = ExperienceLibrary.open(
    "exp.db",
    llm=AnthropicLLM(),                                     # 默认使用 claude-opus-5-5
    embedder=OpenAICompatEmbedder("text-embedding-3-small"),
)
```

`create_llm` / `create_embedder`（以及内置客户端 `GLMCodingPlanLLM`、`DeepSeekLLM`、`AnthropicLLM`、`OpenAICompatLLM`、`AliyunEmbedder`、`ZhipuEmbedder` 和 `OpenAICompatEmbedder`）支持智谱 GLM Coding Plan、DeepSeek、Anthropic、阿里云、智谱以及任意 OpenAI 兼容端点（vLLM、Ollama、托管网关）。在 Python 中打开经验库时，若不指定嵌入器则不使用向量模型：经验按 BM25 关键词检索，可离线使用，结果确定；中文按词切分（安装 `jieba` 后使用其分词，否则按字的二元组）。如需匹配语义相同但措辞不同的文本，可以配置嵌入模型。经验库会记录当前使用的嵌入器，切换时用 `reindex=True` 重新建立索引。命令行和 Web 界面默认为 `auto`：已有经验库沿用建库时的嵌入器；新建经验库在设置了 `DASHSCOPE_API_KEY` 时使用阿里云 Qwen 嵌入模型（`aliyun`），否则使用 BM25。

## 集成

**MCP。** `agentexp mcp --db exp.db` 向 MCP 客户端提供 `exp_consult`、`exp_feedback`、`exp_record_trajectory`、`exp_propose`、`exp_show`，以及在配置 `--llm` 时提供 `exp_revise`。`exp_consult` 接受 `project`（名称或 id）、`facts`、`task_family` 和 `episode_id`，`exp_record_trajectory` 可通过 `episode_id` 关联同一次任务的查询记录；传入 `--judge` 和 `--min-relevance` 可开启模型筛选和相关性过滤。

```bash
claude mcp add agentexp -- agentexp mcp --db ~/.agentexp/exp.db
```

参见 [`examples/03_mcp_claude_code.md`](examples/03_mcp_claude_code.md)。

**Agent Skills。** `lib.import_skills("skills/")` 将包含 `SKILL.md` 的目录导入为人工编写的操作流程。参见 [`examples/02_import_skills.py`](examples/02_import_skills.py)。

**对话记录。** `Trajectory.from_openai_messages(...)` 和 `Trajectory.from_anthropic_messages(...)` 可以将含有工具调用的对话记录转换为轨迹。

**经验包。** 使用 `lib.export_pack("pack.jsonl")` 和 `lib.import_pack(...)` 在经验库之间共享经验。导入的经验以候选状态进入目标经验库。

## Web UI

```bash
pip install "agentexp[ui]"
ZHIPUAI_API_KEY=... agentexp ui --db demo.db        # http://127.0.0.1:8765（默认使用 glm）
agentexp ui --llm deepseek --judge                 # 或指定其他模型与模型筛选
agentexp ui        # 之后：直接打开上次使用的经验库和模型
```

![AgentExp Web UI：同一任务不使用经验与使用经验的左右对比](docs/images/web-ui.png)

本地网页会把同一任务交给真实模型作答，左右分栏对比不用经验与使用经验的结果，并支持判定结果、让经验库从运行中学习。在设置页开启网页搜索（`agentexp.search` / `TavilySearch`，需配置 `TAVILY_API_KEY`）后，还会增加第三栏「经验 + 网页搜索」，展示带 `[n]` 引用的回答；搜索结果仅用于当次作答和判定，不会写入经验库。会话保存在经验库中，并像桌面聊天客户端一样按项目分组。其他页面展示学到的经验、每条经验单元及其历史，以及经验质量（模型评审、结构诊断和 §7.2 审计）。你还可以从文章或论文（粘贴、上传或通过网址获取）、已存储的轨迹或 Agent Skills 中学习经验。此外还有检索调试、批量评估，以及设置页（模型、向量模型、网页搜索、API Key 与经验库文件；在页面填写的 API Key 会保存到 `settings.yaml` 同目录的 `.env` 中）。界面支持中英文切换。详见 [`src/agentexp/web/README.md`](src/agentexp/web/README.md)。

## 命令行

```bash
agentexp ingest run.json --format openai --outcome success   # 形成候选经验
agentexp read paper.pdf --llm deepseek --focus "编码智能体" --project billing-api   # 从文档中学习经验
agentexp projects --add billing-api --description "the billing service"
agentexp maintain --dry-run                                   # 预览维护计划
agentexp maintain --relate --llm deepseek                     # 同时由模型判断新经验单元的关系
agentexp mcp --db exp.db --llm deepseek --judge --min-relevance 0.2
agentexp ui --judge
agentexp search "ModuleNotFoundError: No module named 'yaml'"
agentexp assess --queries held_out.jsonl                     # 检查过长、绑定案例或无法检索的经验
agentexp assess --review missing --llm deepseek              # 让模型评审每条经验
agentexp show exp_1234abcd
agentexp list --status admitted
agentexp import-skills ./skills
agentexp export pack.jsonl && agentexp import-pack pack.jsonl --project billing-api
agentexp stats
```

`--llm` 可选 `glm[:model]`（默认 GLM-5.4）、`deepseek[:model]`、`anthropic[:model]` 或 `openai:<model>@<base_url>`；不指定时，经验形成使用启发式规则。`--embedder` 可选 `auto`（默认：沿用经验库的嵌入器；新建经验库在设置了 `DASHSCOPE_API_KEY` 时用 `aliyun`，否则用 `bm25`）、`bm25`（不使用向量）、`aliyun[:model]`、`zhipu[:model]`、`openai:<model>` 或 `st:<sentence-transformers 模型>`。

## 路线图

- **0.2** 计划提供 Claude Agent SDK、OpenAI Agents SDK 和 LangGraph 适配器，支持将操作流程导出为 Agent Skills，并增加 Neo4j 和 Kuzu 后端。

针对综述中三类改进主张的评估协议已在 `agentexp.evaluation` 中提供（示例见 [`examples/05_downstream_eval.py`](examples/05_downstream_eval.py)，设计见 [docs/design.md](docs/design.md) 第 12 节）：

- 固定经验复用：`compare_access` 比较使用冻结经验库与无经验库的表现。
- 反馈驱动的持续改进：`stream_comparison` 与 `checkpoint_audit` 比较闭环更新的经验库与从起点冻结的副本。
- 学习机制改进：`mechanism_contrast` 从共同起点比较不同的学习机制；机制由 `agentexp.mechanism` 按配置自动生成版本号，并记录修订来源。

## 开发

```bash
uv sync --extra all
uv run pytest
uv run ruff check
```

架构设计和实现约束见 [docs/design.md](docs/design.md)；`src/agentexp/` 下每个模块都有 README，说明其负责的部分。

## 引用

如果你使用了 AgentExp，请用以下 BibTeX 条目引用这篇综述。

```bibtex
@misc{yan2026trajectories,
  title        = {From Trajectories to Experience: A Survey of Experience-Driven {LLM} Agents},
  author       = {Yan, Xiaohui and Zhang, Yingchen and Liu, Shiyao and
                  Huang, Xiaofei and Yue, Yuxin and Xia, Zaiyu and Yao, Jiayu and
                  Chen, Xinjie and Hu, Yun and Li, Furong and Liu, Shenghua and
                  Fan, Yixing and Li, Zixuan and Zhang, Ruqing and Guo, Jiafeng},
  year         = {2026},
  howpublished = {Preprints.org},
  url          = {https://www.preprints.org/manuscript/202610.0937},
  note         = {Preprint}
}
```

## 许可证

Apache-2.0
