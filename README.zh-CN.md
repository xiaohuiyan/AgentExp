# AgentExp

[English](README.md) | **简体中文**

**开源的 Agent 经验引擎（Agent Experience Engine）——让 Claude Code、Coding Agent 和你的自研智能体不再重复踩同一个坑。**

> **Memory 记住“发生过什么”，Skills 规定“静态流程怎么走”，AgentExp 沉淀“什么决策有效、什么坑别再踩”**——每条经验都有真实轨迹证据、有适用条件校验、有版本历史，可审计、可合并、可回滚，全部保存在单个 SQLite 文件中。

智能体在一次会话中排除了一个坑，下次换个会话或遇到类似问题时，往往还会再走一遍弯路。**AgentExp** 把任务执行中的成败提炼为结构化的**经验（Experience）**，在下次触发前先校验适用条件再注入，并持续进行去重、冲突消解、精炼、合并与淘汰。

![AgentExp Web 工作台：同一个任务在无经验与有经验时的回答并排对比](docs/images/web-ui.png)

> 当前为预发布版本 `0.1.0.dev0`。方法论基于综述[《From Trajectories to Experience: A Survey of Experience-Driven LLM Agents》](https://www.preprints.org/manuscript/202610.0937)（[论文列表](https://github.com/xiaohuiyan/awesome-experience-driven-agents)）。

---

## 为什么需要经验引擎（Experience Engine）？

| | Agent Memory / RAG | Agent Skills (`SKILL.md`) | **AgentExp（经验引擎）** |
|---|---|---|---|
| **存什么** | 历史事实、对话片段、向量块 | 人工编写的静态操作手册 | 带证据的可执行教训、流程与先例 |
| **怎么触发** | 相似度 Top-K 召回 | 手动调用或提示词匹配 | 意图检索 + **适用条件逐条校验**后再注入 |
| **如何演化** | 只增不减，越用越脏 | 靠人手动改文档 | 版本化维护：准入、去重、冲突检测、精炼、合并、淘汰、回滚 |
| **如何验证有效** | 很难判断某条记忆是否帮上忙 | 无效果追踪 | 独立追踪实际采纳率与下游任务**效用（Utility）** |
| **可迁移性** | 绑定特定向量库/框架 | Markdown 目录 | 单文件 SQLite + 可分享的 `.jsonl` **经验包（Experience Pack）** |

---

## 快速开始

按你的使用场景选择入口：

### 1. Claude Code / Coding Agent 玩家（零感知 Hooks 或 MCP）

```bash
pip install "agentexp[mcp]"
```

**方式 A — 生命周期 Hooks（推荐，无需提醒 Agent 调工具）：**  
直接接入 Claude Code 的 `UserPromptSubmit`、`PreToolUse`、`PostToolUse`、`PostToolUseFailure` 和 `Stop` 钩子。任务开始、执行危险 Bash 命令前、工具报错后**自动查经验**；自动捕获 `pytest` / `cargo test` / `npm test` 真实测试结果；会话结束时在**后台自动学习**；按仓库目录（`cwd`）自动隔离项目经验。

```bash
# Claude Code (~/.claude/settings.json)
agentexp hooks-config --db ~/.agentexp/exp.db --llm anthropic

# Antigravity (~/.gemini/config/hooks.json)
agentexp agy-hooks-config --db ~/.agentexp/exp.db --llm openai:gpt-4o-mini
```

将输出的 `"hooks"` 合并到 `~/.claude/settings.json`（Claude Code），或将 `"agentexp"` 合并到 `~/.gemini/config/hooks.json`（Antigravity）即可。

**方式 B — MCP Server（支持 Claude Code、Claude Desktop 及任意 MCP 客户端）：**

```bash
claude mcp add agentexp -- agentexp mcp --db ~/.agentexp/exp.db
```

通过 stdio 暴露 `exp_consult`、`exp_feedback`、`exp_record_trajectory`、`exp_propose`、`exp_show`。完整配置、模型参数与多项目隔离见 [`examples/03_mcp_claude_code.md`](examples/03_mcp_claude_code.md)。

---

### 2. 自研 Agent 工程师（Python SDK）

```bash
pip install agentexp
```

无需 API Key 即可离线运行（启发式规则 + BM25），也可接入任意 LLM 与向量模型实现语义提炼和检索：

```python
from agentexp import Context, ExperienceLibrary, Feedback, Step, Trajectory

with ExperienceLibrary.open("exp.db") as engine:
    # 1. 从已完成的任务轨迹提炼候选经验
    engine.form(trajectory)

    # 2. 维护经验库：准入、去重、冲突处理、淘汰过期经验（全量版本记录）
    engine.maintain()

    # 3. 使用经验：注入前先校验当前上下文与适用条件
    guidance = engine.utilize(
        task="Make the failing tests of the inventory service pass",
        history=[Step(action="run: pytest", observation="ModuleNotFoundError: No module named 'yaml'")],
        context=Context(permissions=["read_env"], executor="claude-sonnet"),
    )

    # 4. 闭环反馈：记录结果及智能体实际采纳的经验条目
    engine.record_outcome(guidance.usage_id, outcome="success", applied=guidance.unit_ids()[:1])
```

运行完整离线示例：`uv run python examples/01_quickstart.py`（更多闭环接入见 [`examples/06_react_harness_closed_loop.py`](examples/06_react_harness_closed_loop.py)）。

---

### 3. 本地 Web 工作台（可视化检视、对比、维护与调试）

想直观查看 Agent 学到了什么、排查某条经验为什么命中或没命中、并排对比有无经验的效果，或从论文/`SKILL.md` 批量蒸馏经验：

```bash
pip install "agentexp[ui]"          # 或在源码目录下：uv sync --extra all

export ANTHROPIC_API_KEY=...        # 或 OPENAI_API_KEY / DEEPSEEK_API_KEY / ZHIPUAI_API_KEY
agentexp ui --db demo.db            # → http://127.0.0.1:8765
```

空库时点击顶部**载入示例**即可体验内置的测试修复案例。API Key 与模型也可直接在**设置**页填写（保存在本地 `settings.yaml` 和 `.env`，不会发送到浏览器）。界面支持中英文切换、浅色/深色主题，无需前端构建或 CDN。

---

## 经验生命周期闭环

```
   任务 / 轨迹 ──▶ 提炼 ──▶ 候选经验 ──▶ 准入 ──▶ 条件校验后注入 ──▶ 结果反馈
                               ▲                                         │
    文档 · 论文 · SKILL.md ────┘         去重 · 冲突消解 · 精炼 · 合并 · 淘汰
```

1. **获取（Acquire）**：从任务轨迹（Hooks / MCP / SDK）、技术文档与论文（`.txt` / `.md` / `.pdf` / `.html` / arXiv URL，带原文引文校验）或 Agent Skills（`SKILL.md` 目录、zip、GitHub URL）中提炼可执行经验。
2. **使用（Utilize）**：支持 BM25 与向量检索，经由带类型的图关系（`fixed_by`、`requires`、`contradicts`、`supersedes`）扩展候选，并在注入前逐条校验适用条件。
3. **维护（Maintain）**：支持去重、冲突检测、按失败记录或人工反馈精炼、合并、聚类提炼为通用规则、带覆盖度保护的淘汰。**每次操作均先预览、写入版本历史，并支持一键回滚。**
4. **评估与分享（Evaluate & Share）**：支持无副作用的检索调试、在副本上运行成对 A/B 批量评测，并可通过 **Experience Pack（经验包）**在团队或仓库间共享经验：

```bash
agentexp export team-pack.jsonl --db ~/.agentexp/exp.db
agentexp import-pack team-pack.jsonl --db ~/.agentexp/exp.db
```

仓库自带示例经验包 [`docs/packs/agentExp-paper.jsonl`](docs/packs/agentExp-paper.jsonl)（从综述中提炼的 231 条经验）。

---

## 什么是一条经验

v11 数据模型将每条经验表示为 `E = <意图, 指导, 适用条件, 证据, 可靠性>`：

- **意图（Intent）**：记录任务对象、操作和待决策变量（[意图优先检索](docs/intent-first.md)支持显式启用）。
- **指导（Guidance）**：该做、该避免或该检查什么，形式为*经验教训*、*操作流程*（步骤/代码）或*先例*（轨迹片段）。
- **适用条件（Conditions）**：何时适用；注入前对照当前任务与环境逐条检查。
- **证据（Evidence）**：所依据的轨迹步骤或文档原文段落。
- **可靠性与效用（Reliability & Utility）**：证据支持强度与真实使用增益分开统计。

所有经验、轨迹、评审记录、版本历史和关系图均保存在**单个 SQLite 文件**中。

---

## Web 工作台页面一览

| 分组 | 功能 |
|---|---|
| **会话（Sessions）** | 并排对比无经验与有经验的回答，完整展示检索候选、得分、适用条件检查与注入原文；支持盲评对比、分步决策检索、人工/模型评判学习，按**项目**分组隔离。 |
| **经验库（Experience）** | **经验总览**（按任务族分组卡片）、**经验列表**（全状态筛选、批量准入、证据/版本/关系抽屉）、**质量评估**（健康度、低质问题定位、一键精炼或退役）。 |
| **经验获取** | **从资料中学习**（粘贴/上传/URL/arXiv，强校验引文）、**从轨迹中提炼**、**从 Skill 中提炼**（支持整包导入或蒸馏 `SKILL.md`）。 |
| **经验维护** | **经验去重**、**冲突检测**、**经验精炼**、**经验合并**、**经验淘汰**、**经验提炼**——全部支持预览、版本记录与回滚。 |
| **经验调试** | **检索调试**（只读排查召回与筛选原因）、**批量评估**（在副本上对比有无经验的成功率、转移矩阵与成本）。 |

### 安全边界

- 对比、浏览、检索调试和质量评估**绝不修改**任何经验。
- 仅在显式触发时学习，新经验先以**候选**状态入库。
- 维护操作全量**版本化且可回滚**，退役为软删除。
- 批量评估在经验库**副本**上运行；每次模型和搜索调用均有成本计量。
- Web 界面默认无鉴权且仅监听 `127.0.0.1`，请保持本地访问。

---

## 模型、向量与命令行

| 提供方 | `--llm` | 环境变量 |
|---|---|---|
| Anthropic | `anthropic[:model]` | `ANTHROPIC_API_KEY` |
| OpenAI / vLLM / Ollama / 兼容网关 | `openai:<model>@<base_url>` | `OPENAI_API_KEY` |
| DeepSeek | `deepseek[:model]` | `DEEPSEEK_API_KEY` |
| 智谱 GLM Coding Plan（UI 默认：GLM-5.4） | `glm[:model]` | `ZHIPUAI_API_KEY` |
| Tavily 联网搜索 *（可选，用于 UI 会话对比）* | （设置页） | `TAVILY_API_KEY` |

检索默认使用离线 **BM25**（内置中文分词）。如需语义检索，可通过 `--embedder` 指定 `openai:<model>`、`zhipu`、`st:<sentence-transformers 模型>`，或设置 `DASHSCOPE_API_KEY` 使用阿里云 Qwen 向量模型。

<details>
<summary>可选：为 Web 端经验筛选配置百炼 System One 决策模型</summary>

在 `settings.yaml` 旁的 `.env` 中配置以下变量（复用 `DASHSCOPE_API_KEY`）并重启 `agentexp ui`（详见[业务空间 ID 获取方式](https://help.aliyun.com/zh/model-studio/obtain-the-app-id-and-workspace-id)与 [System One API](https://help.aliyun.com/zh/model-studio/decision-model-api)）：

```dotenv
AGENTEXP_DECISION_MODEL=decision-model
DASHSCOPE_WORKSPACE_ID=替换为实际业务空间ID
DASHSCOPE_REGION=cn-beijing
AGENTEXP_DECISION_MIN_CONFIDENCE=0.5
```

开启“由模型判断经验是否适用”后，System One 每次处理最多 16 条候选（默认置信度阈值 `0.5`）。清空 `AGENTEXP_DECISION_MODEL` 后重启即可恢复原有 Judge。意图优先模式不调用此 Judge。

</details>

**命令行工具**（`agentexp --help`）：

```bash
agentexp hooks-config | mcp | ui | ingest | read | maintain | assess | search | list | show | export | import-pack | stats
```

**纯引擎安装**：`pip install agentexp` 仅安装核心引擎与 CLI，不引入 Web UI 依赖（`import agentexp` 不会加载 `agentexp.web`）。

设计细节、数据模型与不变量见 [docs/design.md](docs/design.md)，Web 端完整参考见 [`src/agentexp/web/README.md`](src/agentexp/web/README.md)。

---

## 开发

```bash
uv sync --extra all
uv run pytest          # 离线运行，无需 API 密钥
uv run ruff check
uv run agentexp ui
```

## 研究与引用

AgentExp 是综述[《From Trajectories to Experience: A Survey of Experience-Driven LLM Agents》](https://www.preprints.org/manuscript/202610.0937)的参考实现引擎（另见[相关论文列表](https://github.com/xiaohuiyan/awesome-experience-driven-agents)）。如在研究中使用，请引用：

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
