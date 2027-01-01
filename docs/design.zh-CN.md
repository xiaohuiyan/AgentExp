# AgentExp 架构与概念设计规范

AgentExp 是一个面向大语言模型（LLM）智能体的经验库系统，也是综述论文 *From Trajectories to Experience: A Survey of Experience-Driven LLM Agents* 的参考实现，可直接投入工程使用：`pip install agentexp`，打开一个本地经验库文件，即可让智能体在执行任务时调用从过往轨迹中提炼出的经验。

本文档确立系统的核心概念、数据模型、模块边界以及代码实现必须遵守的不变量（Invariants）。当代码实现与本文档不一致时，必须修正其中一方，绝不允许二者发生偏离。

## 1. 核心概念（Concepts）

**智能体经验（Agent Experience）** 是植根于一条或多条任务轨迹、在源任务结束后被保留下来，并用于指导后续适用场景的行为引导信息。由此导出三项本质要求：**轨迹证据落地（grounding in trajectories）**、**跨轮次保留（retention beyond the source episode）** 与 **行为引导相关性（behavioral relevance）**。正确性与正收益*不是*成为经验的定义前提，而是经验库需要持续检验并记录的属性。

### 五元组表示与正交概念边界

每个 **经验单元（Experience Unit）** 沿五个正交维度刻画，记为 $E_i = \langle o_i, g_i, c_i, e_i, r_i \rangle$（在综述四元组 $\langle g, c, e, r \rangle$ 基础上，将单元所服务的“目标决策意图 $o$”从“运行时适用约束 $c$”中独立分离）：

| 维度 | 字段 | 含义 |
| :--- | :--- | :--- |
| 目标意图 $o$ | `goal` | 该经验单元所服务的功能目标或抽象决策点，需与其粒度（`granularity`）对齐。 |
| 行为指导 $g$ | `guidance` | 指示智能体应当执行、避免、检查或参考的内容，及其背后的机理分析与分支判据。 |
| 适用条件 $c$ | `conditions` | 经验生效所依赖的运行时触发状态、环境、工具、权限、执行器假设，以及排除边界。 |
| 轨迹证据 $e$ | `evidence` | 指向支撑该经验的轨迹片段或源文献段落的引用，以及反例引用。 |
| 可靠性评估 $r$ | `reliability` | 现有证据支持度的强弱以及剩余的不确定性。 |

为防止不同字段在抽取与维护时退化为同义反复，系统固定三条正交边界：

- **`goal`（$o$）与 `conditions`（$c$）的边界**：`goal` 回答 **解决什么功能目标或决策选择**（例如“程序变体差分测试用例生成”），不包含运行时环境限定；`conditions` 回答 **在什么触发状态、环境、工具与权限约束下适用**（`when` 与正向 `Condition` 项）或 **何时严禁使用**（`excludes=True`）。
- **核心指令、`analysis`、`decision_guide` 与 `excludes` 的边界**：在语义层与流程层 `guidance` 内部，核心指令（`Lesson.text` 或 `Procedure.steps`）陈述具体行动；`analysis` 陈述背后的通用问题机理（出了什么问题、原因为何、如何显现）；`decision_guide` 陈述执行期多分支权衡判据（可观测信号、验证检查项，以及存在多个有效备选方案时的 `if-then` 取舍）。而 **何时完全不应遵循该经验** 绝不放入 `decision_guide`，必须表示为 `conditions` 中的排除条件（`excludes=True`），以便在选择阶段自动过滤并从正向检索键中剔除。
- **表征形式（Form）与结果类型（Type）正交**：每个经验单元具有以下三种表征形式之一：
  - **轨迹级（`trajectory`）** —— **先例（Precedent）**：保留下来的完整轨迹或关键片段，供可比场景参考；
  - **语义级（`semantic`）** —— **经验教训（Lesson）**：无需重放源轨迹即可独立理解的陈述性决策准则；
  - **流程级（`procedural`）** —— **操作流程（Procedure）**：可复用的步骤序列、参数、前置条件、终止判据或代码。

  独立于表征形式，经验单元还可按其提炼所依据的成败结构打上 **类型（Type）** 标签：`success`（成功经验）、`failure`（失败教训）、`comparative`（对比经验）、`corrective`（纠错经验）。

### 可靠性（Reliability）与效用（Utility）分离

**可靠性不等于效用。** 可靠性衡量“在所声明的适用条件下，指导内容是否得到充分的证据支持”，属于单元的内在属性并直接存储在经验单元上；效用衡量“对于特定执行器（Executor）和任务族，调用该经验是否带来实际收益”，取决于交互上下文，作为以 `(unit, executor, task_family)` 为键的使用统计独立存储（每个任务轮次无论咨询多少次仅记一条记录），并导出两项估计：

- `utility()` —— 实际应用（`applied`）了该单元的任务成功率，用于候选排序；
- `utility_gain()` —— 应用该单元的任务与可比基线任务之间的成功率增益（按 `(task_family, error_triggered)` 分层对比；当 `task_family` 未设置时，仅与该单元至少被检索召回或纳入候选的反事实轮次对比），用于淘汰判定。

单纯看成功率无法区分“任务本身简单而冗余的单元”与“专用于攻坚高难任务的单元”；而将错误触发后的恢复轮次与无错顺畅运行的轮次直接对比，则会错误惩罚专门用于故障恢复的经验。这两项统计均为观测性估计（因为是否采纳由智能体自主决定）；成对受控检验（第 8 节）才提供干预性因果证据。

### 经验来源与静态文档的“研究轨迹逆向还原”

指导内容的来源记录在 `origin` 字段中：`agent_formed`（智能体形成）、`human_authored`（人工编写）或 `imported`（外部导入）。人类基于自身工程实践编写的技能（Skills）本质上是植根于人类实践轨迹的经验，通过导入与准入直接入库（`origin="human_authored"`），不经过经验形成器，通常也不附带机器轨迹证据。

学术论文、技术报告与故障复盘文档则是 **作者已执行过的研究或工程探索轨迹（$T_{\text{study}}$）的提炼与沉淀**。阅读静态文档的过程本身绝*不是*产生经验的轨迹——逐段翻页读取只是文本 I/O，既无决策干预也无环境反馈。因此，从文档中提取经验的本质是 **通过阅读逆向还原文档背后的研究/实践轨迹，再在还原出的轨迹上提取经验**：

$$\text{真实研究/实践轨迹 } T_{\text{study}} \xrightarrow{\text{作者提炼沉淀}} \text{静态文档 } D \xrightarrow{\text{阅读逆向还原}} \hat{T}_{\text{study}} \xrightarrow{\text{经验形成}} \{E_i\}$$

在一篇论文或技术报告中，$\hat{T}_{\text{study}}$ 的完整因果要素往往分散在不同章节：问题定义给出任务瓶颈与核心决策点（`goal`）；基线缺陷与错误分析对应负向轨迹（$T^-$）；所提方法机制对应正向干预步骤（$T^+$）；消融实验提供天然的受控正负对比轨迹对（$T^+ \text{ vs. } T^-_{\text{abl}}$，支撑 `decision_guide` 中的分支权衡）；实验设置界定生效范围（`scope`）；局限性章节揭示失效边界（`excludes=True`）。在此框架下，系统严格区分两类证据状态：

1. **原研究实证支持 vs. 本地智能体执行验证**：在原文档声明的研究设定（`scope`）内，逆向还原出的轨迹能够明确区分经实证验证有效的机制与被消融证伪的基线做法，并通过锚定原文段落与逐字引文杜绝幻觉。但相对于本系统的执行智能体而言，任何从文本逆向提取的经验都 **尚未在本地任务执行中得到观测验证**：因此单元入库时记为 `origin="imported"`、`source="doc:<title>"`，并在 `Reliability` 中注明 `"Learned from a document; not yet observed in execution."`。一旦智能体在实际任务中应用了该单元，其本地成败与效用增益将与其他单元按完全一致的方式追踪；若源文档被标记失效（`invalidate()`），所有衍生单元的支持证据也会随之撤回。
2. **源文档发布时间（`source_time`）**：研究成果的发表年代直接影响其前提假设（模型代际、API 形态、评测基准）在当下是否仍然成立。文档经验单元将发布日期记录为 `source_time`（`YYYY`、`YYYY-MM` 或 `YYYY-MM-DD`，精度绝不超过源信息实际声明的粒度）。优先级依次为：调用方显式传入 $\rightarrow$ 文档自身元数据（HTML 学术引用标签、Dublin Core、文章发布日期标签，或 URL/文件名中的 arXiv、ACL Anthology 编号）$\rightarrow$ 正文明确写出且年份在原文中可核实的发表日期。PDF 文件的创建时间不是发表日期，不予采信；均无据可查时保持 `None`，绝不猜测。本地轨迹单元与技能留空该字段（其时间为 `created_at`）。旧库单元可通过 `backfill_source_times`（`agentexp backfill-source-time`）确定性回填，或按源路径片段批量标注（如 `--venue ACL26=2026-01-05`），每次变更均生成可回滚的版本历史。

### 决策点、方案提纲与经验的作用机制

经验作用于“决策”而非宽泛的“话题”。对于任意任务请求 $q$——无论是生成开放式技术方案 $y$，还是在多步交互轨迹 $T = (q, h, f)$ 中执行行动计划——系统将常被混为一谈的“输出或计划结构”拆解为三个层次：

- **决策点集合（Decision points）** $D(q) = \{d_1, \dots, d_n\}$ 属于任务 $q$ 本身。每个决策点是求解方案必须在若干备选空间中表明立场或完成核查的关键选择点；遗漏该点或选错方向都会拉低结果质量。无论由谁求解、采用何种形式组织，$D(q)$ 由任务客观固定。智能体无法直接观测真实的 $D(q)$，只能基于估计集 $\hat{D}(q)$ 工作（例如任务开始前通过简短分析拆解出的 `Query.points`，见第 7 节）。
- **提纲 / 计划覆盖集（Outline）** $C(y) \subseteq D(q)$ 属于具体的候选回答或执行计划 $y$：即 $y$ 实际触及了哪些决策点，以及为每个决策点分配了多少篇幅或执行预算。章节标题与先后顺序只是呈现形式，核心在于覆盖了 $D(q)$ 中的哪些点。
- **立场与决策内容（Positions）** 是 $y$ 在每个已覆盖决策点 $d \in C(y)$ 上的实质内容：选定的方案或动作、依据及实施细节——有对错与深浅之分。

在经验单元一侧，`unit.goal`（$o_i$）正是该单元声明自己所挂载的抽象决策点，并在 `unit.conditions`（$c_i$）成立时为特定选项提供正向或反向论据。向任务注入经验会对 $y$ 产生三种效应：

1. **深化（Deepen）** 已在提纲 $C(y)$ 中的决策点：提供更优选项、关键边界或隐蔽陷阱。这是经验产生正向收益的主要来源。
2. **补盲（Add）** 初始提纲遗漏的决策点：纠错型经验点出初始估计 $\hat{D}(q)$ 忽略的关键核查点 $d \in D(q)$。
3. **挤占（Crowd out）**：将回答篇幅或执行计划牵引向被注入经验所触及的局部点，导致 $D(q)$ 中的其他必要决策点从 $C(y)$ 中滑落——即使输出内容本身没有任何错误陈述，整体覆盖度也会下降。

```
任务请求 q
 └─ 决策点集合 D(q)                           由任务固定，对所有求解者一致
     ├─ d1  决策问题 ── 选项空间 {a, b, …}
     │    └─ 单元 e3 (goal ≈ d1): 在 <conditions> 下支持选 b     (1) 深化 d1
     ├─ d2  决策问题 ── 选项空间
     ├─ d3  决策问题 ── 选项空间
     │    └─ 单元 e5 (goal ≈ d3): 在 <conditions> 下反对选 a     (1) 深化 d3
     └─ d4  决策问题 ── 选项空间   (初始估计 D̂(q) 遗漏)
          └─ 单元 e7 点出该决策点                                (2) 补盲 d4

求解方案 / 回答 y
 ├─ 提纲覆盖 C(y) ⊆ D(q): y 实际覆盖的决策点及各自获得的预算分配
 └─ 具体立场 (针对 C(y) 中每个 d): 所选方案/动作、理由与核查细节

由谁主导提纲决定了效应 (3) 是否会发生:

 由任务主导提纲 (基于 D̂(q))                由经验单元主导提纲 (围绕选中单元编排计划)
   d1  ← 挂载 e3                             围绕 e3 展开大量步骤 ........ 篇幅膨胀
   d2                                        围绕 e5 展开大量步骤 ........ 篇幅膨胀
   d3  ← 挂载 e5                             d2, d4 被挤出提纲             (3) 挤占效应
   d4  ← 挂载 e7
```

**提纲应当由更完整的一方主导，具体立场应当由更专精的一方提供。** 当执行器模型本身已能较好把握任务的全局决策框架，而经验库中存放的是单点研究结论（如从论文中提炼的经验单元）时，应由任务的 $\hat{D}(q)$ 锚定提纲，让经验单元局部挂载到对应决策点上；唯有当模型对某类任务了解甚少，而库中恰好存有完整且久经验证的操作流程时，才应由流程单元主导全局步骤。在评估中（第 12 节），评分细则（Rubric item）等于“决策点 + 期望立场”，而运行期的 $\hat{D}(q)$ 只能包含不含答案的决策问题本身（类似于 QOC 设计空间分析中的 *Question*、IBIS 中的 *Issue* 或无答案核查清单，区别于只陈述事实碎片的 QA Nugget）。

这一三分法同时解释了为何单一评测指标会产生误导：检查点覆盖率衡量 $C(y)$ 对 $D(q)$ 的覆盖，从而捕捉挤占效应（3）；成对偏好评估衡量具体立场的深度，主要反映深化效应（1）；仅在启用经验时命中的检查点则度量补盲效应（2）。

> **实证注记（`experiments/nlp_frontier`）**：在 60 个开放式前沿研究设计任务上，原策略综合适配器围绕选中的论文经验生成计划。与无经验基线相比，回答多命中 12 个检查点（效应 2），也漏掉了基线已命中的 26 个检查点（效应 3，主要集中在数据去污染、PII 过滤等标准环节），且注入单元越多覆盖率下降越明显。目前检索层已通过 `Query.points` 支持传入 $\hat{D}(q)$（Web UI 分阶段模式会在咨询前先行拆解决策点），围绕选中经验构建计划的 `StrategySynthesis` 适配器已移除。当查询自带决策点且有经验可用时，`SituatedGuidance` 以无编号的问题清单开头，优先保留查询给出的问题。查询未带决策点时，`Judge` 看到候选经验后列出的问题容易偏向候选经验的话题，因此提示中省略完整清单。两种情况下，已关联问题的经验条目都会通过 `Bears on:` 注明对应问题。回答和复核均遵循用户指定的格式，避免照搬内部清单。

## 2. 生命周期与系统不变量（Lifecycle & Invariants）

系统将综述定义的四项生命周期职责实现为四个相互独立的子包：

| 生命周期阶段 | Python 包 | 核心问题 | 输出产物 |
| :--- | :--- | :--- | :--- |
| 经验形成（Formation） | `agentexp.formation` | 能从直接执行轨迹或逆向还原轨迹中学到什么可复用指导？ | `candidate` 候选单元（`FormationResult`） |
| 经验组织（Organization） | `agentexp.organization` | 如何为经验建立多维索引与关系边以便后续精准召回与解读？ | 类型化索引键（`IndexKey`）与图关系（`Relation`） |
| 经验利用（Utilization） | `agentexp.utilization` | 何时以及如何让保留的经验指导当前决策？ | 情境化指导 $A_{k,t}$（可能为空） |
| 经验维护（Maintenance） | `agentexp.maintenance` | 哪些经验应当准入、合并、精炼或淘汰？ | 带完整版本历史的库更新（`MaintenancePlan`） |

综述中的闭环公式直接映射至门面类 `ExperienceLibrary`：

```
A_{k,t}    = Utilize(R_k, q_k, h_{k,<=t})   -> ExperienceLibrary.utilize(...)
(y_k, T_k) = Execute(q_k, R_k)              -> 外部执行智能体（位于经验库之外）
E_k        = Form(T_k, R_k, H_<k)           -> ExperienceLibrary.form(trajectory)
R_{k+1}    = Update(R_k, E_k, T_k)          -> ExperienceLibrary.maintain(candidates)
```

### 系统不变量（Invariants）

以下不变量直接导出自职责边界，并由自动化测试集强制守卫：

1. **形成阶段只提议不入库**：`form()` 返回的所有单元状态均为 `status="candidate"`；唯有维护模块能将单元状态迁移至 `admitted`、`deferred`、`rejected` 或 `retired`。
2. **仅准入单元对在线检索可见**：唯有 `admitted` 状态的单元持有活跃检索索引键并可被 `utilize()` 召回；`candidate`、`deferred`、`rejected` 与 `retired` 单元对在线检索完全隔离。
3. **检索召回不等于实际使用**：检索构建候选池，选择确定供给集，智能体自行决定是否采纳。`UsageEvent` 分别独立统计 *retrieved*、*selected*、*supplied* 与 *applied*，且唯有带任务结果的 *applied* 记录才计入效用估计。每次事件同时记录供给单元的版本号及智能体实际读到的适配文本。
4. **情境适配是瞬态的**：`utilize()` 仅针对当前决策返回瞬态的 `SituatedGuidance`，绝不写入新单元或修改已有单元。将轮次内的临场修正沉淀为长期经验，必须像其他候选一样重新经过 `form()` 与 `maintain()`。
5. **形成期强制校验溯源落地**：每条 `EvidenceRef` 必须指向被引用源记录中真实存在的区间（`step_span`）。经模型改写或提炼生成的内容必须标记 `derived=True`，不得伪装成原始执行观测。
6. **强制要求目标意图与适用条件**：本地形成器产出（`formed_by` 非空）的新候选单元若缺失目标 `goal` 或适用条件 `conditions`，将在形成校验与支持度检查中直接拒绝，从源头阻断无头规则与过度泛化。历史存量单元、外部导入包（`pack:`）及未经形成器直接导入的记录在回填前保持兼容。
7. **每次更新均留存可回滚版本**：维护模块每次写入都会追加一条不可变历史快照，记录操作类型、所依据的 `check_level`、当前 `mechanism_id` 及变更前完整快照，支持通过 `rollback()` 任意回滚。唯一例外是对已退役或已拒绝单元显式调用 `purge()`（用于隐私擦除或去污染），该操作会彻底清除正文与历史快照并仅留存墓碑记录。
8. **人工编写技能受写保护**：当 `protect_authored=True` 时，维护模块可以淘汰或调整 `human_authored` 单元的项目作用域，但绝不改写其指导正文或适用条件。

## 3. 数据模型（Data Model）

所有领域记录均定义为 `agentexp.model` 中的 Pydantic v2 模型。

### 轨迹（Trajectory）

$T = (q, h, f)$：由任务请求 $q$、交互步骤历史 $h$ 以及结果与反馈信号 $f$ 组成。

```
Trajectory
  id, task (q), steps: [Step(observation, action, thought?, error?)], output? (y)
  feedback: [Feedback(source = env | verifier | self | model | human, value?, text, step_span?)]
  outcome = success | failure | partial | unknown
  end = completed | terminated | budget_exhausted
  executor: Executor(model?, agent?, tools), environment: {...}, tags, task_family?, project?,
  attempt_group?, created_at
```

智能体自评结果标签（`source="self"`）与独立验证信号（`env`、`verifier`、`human`）严格区分，供形成与维护阶段赋予不同可信度权重。带有 `step_span` 的反馈仅评估对应步骤而非全局成败，构造时自动校验区间合法性。针对同一目标的重试或并行采样共享 `attempt_group`，以便执行成对对比学习。事后发现有误的结果标签必须通过 `relabel()`（第 8 节）修正，严禁静默篡改原记录。

### 经验单元（ExperienceUnit）

```
ExperienceUnit
  id, form = trajectory | semantic | procedural
  title            面向人工浏览的简短标题（缺省由 default_title 生成；不参与检索索引与哈希）
  goal     (o)     所服务的功能目标或抽象决策点，与 granularity 粒度对齐
  types ⊆ {success, failure, comparative, corrective}
  granularity = task | subtask | step
  application? = interpretation | generation | decision | procedure_reuse | evaluation
  guidance  (g): Precedent(trajectory_id, step_span?, summary)
               | Lesson(text, analysis, decision_guide)
               | Procedure(name, description, steps, params, preconditions, termination?,
                           body?, code?, language?, analysis, decision_guide)
  conditions (c): Conditions(when, items: [Condition(kind, statement, essential, key?,
                                                     excludes)])
                  kind = task | environment | tool | permission | executor
  evidence  (e): [EvidenceRef(trajectory_id, step_span?, role = supports | contradicts,
                              derived, note)]
  reliability (r): Reliability(alpha, beta, check_level, label_source?, notes)
                   check_level = none | support | paired | collection
  reminder?        单行习惯提醒词，在单元启用期间追加于每轮请求末尾
  status = candidate | deferred | admitted | rejected | retired
  origin = agent_formed | human_authored | imported
  formed_by?       产出该单元的本地形成器名称
  source?          非本地交互轮次直接生成时的来源标识：
                   skills:<dir> | pack:<file> | doc:<title> | skill:<name>
  source_time?     源文档发布时间（YYYY | YYYY-MM | YYYY-MM-DD）；仅作溯源，不计入 content_hash()
  domain?          文档提取经验的受控两级学科领域（"<L1> / <L2>"）
  lineage          被本单元吸收或合并的源单元 ID 列表
  producers        源轨迹的执行器模型名称列表
  mechanism_id?    本地形成该单元时激活的学习机制 ID（第 13 节）；外部 pack 与直接导入的技能为 None
  project?         所属项目作用域 ID；通用经验为 None（不计入 content_hash()）
  version, tags, flags, task_family?, created_at, updated_at
```

`Reliability` 采用 $\mathrm{Beta}(\alpha, \beta)$ 汇总支持证据与反例证据，其均值与方差表达带不确定性的证据支持度估计，而非经过校准的任务成功概率。`content_hash()` 对 `guidance`、`conditions` 与非空 `goal` 计算摘要（排除 `title`、`project`、`source_time`、状态与可靠性），用于判定质量审阅记录（第 12 节）在单元更新后是否依然有效。

### 关系（Relation）

```
Relation(id, type, src, dst, weight, evidence: [EvidenceRef],
         check = observed | llm_judged | similarity | declared)
```

关系边的语义类型 `type` 必须结合其验证方式 `check` 一同解读：真实执行观测到的修复链（`observed`）、向量近邻（`similarity`）、人工显式声明（`declared`）与模型推断的关系（`llm_judged`）具有截然不同的证据强度。

### 项目与会话（Project & Session）

```
Project(id, name, description, path?, created_at, updated_at)
Session(id, project?, title, turns: [...], created_at, updated_at)
```

`Project` 将同一代码仓或服务下的轨迹、会话与经验归组管理。`path` 供命令行/IDE 生命周期钩子根据工作目录 `cwd` 自动匹配项目作用域，核心检索与维护逻辑本身不依赖文件系统路径。项目内轨迹形成的经验自动继承其 `project` ID；`project=None` 则为跨项目共享的 *通用经验（general）*。`Session` 持久化保存 Web UI 的多轮对比会话（左右两侧回答、供给指导、盲评/人工裁决及新学到的经验），刷新页面后仍可继续评判与学习。

## 4. 经验形成（Formation）

形成器协议（`agentexp.formation.base`）：
`form(trajectory: Trajectory, context: FormationContext) -> FormationResult`（统一返回候选 `units`、提议的 `relations`、衍生 `trajectories`、被拒候选及原因 `rejected`、错误列表 `errors` 以及计量的 `cost`）。

### 执行轨迹形成器

| 形成器 | 表征形式 | 经验类型 | 形成机制 |
| :--- | :--- | :--- | :--- |
| `PrecedentFormer` | `trajectory` | `success` / `failure` | 筛选、切分并摘要可复用的关键轨迹片段 |
| `ReflectiveLessonFormer` | `semantic` | `failure` / `success` | 对单条执行轨迹进行根因反思，提炼行动准则 |
| `ContrastiveLessonFormer` | `semantic` | `comparative` | 对比同一 `attempt_group` 或 `task_family` 下的成功与失败尝试 |
| `GeneralizingLessonFormer` | `semantic` | 任意 | 从同一任务族的多条轨迹中归纳共性规律 |
| `ProcedureFormer` | `procedural` | `success` | 抽取参数化操作流程；可选接入 `Verifier` 重放校验 |
| `CorrectiveFormer` | `semantic` | `corrective` | 将报错步骤与真正改变状态的修复步骤关联，并提议 `fixed_by` 边 |

- **增量提取与结构化校验**：基于 LLM 的形成器强制要求结构化输出并严格校验，格式非法时宁可返回空结果也绝不退回粗糙的启发式拼接。`ExperienceLibrary.form()` 会将当前库中相关的已准入经验传入 `FormationContext.existing`（$R_k$），引导模型只提取**增量知识（delta knowledge）**而非重复已有规则，并将对比历史严格限制在兼容项目作用域内的同 `attempt_group` 或 `task_family`。离线模式（`llm=None`）下 `default_formers(llm)` 默认启用 `PrecedentFormer`；配置 LLM 时默认启用语义与流程形成器。
- **同轮候选隔离传递**：各形成器按顺序执行，`form()` 将前面已产出且通过校验的教训与流程放入 `FormationContext.proposed` 传给后续形成器，并在提示词中与已准入的 `existing` 分开列示。单轨迹形成器不得重复转述这些候选；`ContrastiveLessonFormer` 与 `GeneralizingLessonFormer` 可在引用多条轨迹证据的前提下重新提炼，避免单轨迹候选挤掉证据更充分的版本。`ProcedureFormer` 仅查看同轮已生成的流程，从而仍可针对纠错教训抽取对应操作流程并建立 `implemented_by` 关联。
- **证据下限与排除边界**：对比型与泛化型教训必须至少引用两条不同轨迹；流程需要至少两个不同的动作；仅当所引步骤明确展示了不适用边界时，才允许声明 `excludes=True` 条件。
- **修复确认机制**：默认以失败命令的下一次重跑（忽略选项参数）是否成功作为修复确认。仅当该命令从未再次运行时，才允许以通过的局部测试重跑作为确认：它必须覆盖输出中报告的全部失败测试（若输出不含已知格式的失败列表，则所有目标都须在非通过诊断输出中被提及），且此前必须经过修改环境的步骤。
- **实现关联与准入前校验**：`agentexp.formation.checks` 强制执行不变量 5 和 6，并拒绝不含指令正文的教训。随后 `form()` 调用 `link_implementations`：若同一轮轨迹生成的某条 `Lesson` 引用的所有步骤区间均落在同轮生成的某条 `Procedure` 区间内，则自动建立一条 `check="observed"` 的 `implemented_by` 关系边。

### 单元结构、自回归锚定与语言策略

- **目标自回归锚定与标题生成**：LLM 形成器在生成指令正文前，按顺序先输出 `title` 和 `goal`，利用目标决策意图对后续指令进行自回归锚定。规则形成器从源任务或修复动作中推导 `goal`，导入技能从 YAML front matter 描述中提炼 `goal`；旧库缺失 `goal` 的单元可通过 `backfill_goals`（`agentexp backfill-goal`）按断点续传批次自动补齐。所有单元均配有简短的 `title`（未显式提供时由 `default_title()` 兜底生成）。
- **可迁移机理分析（`analysis` 与 `decision_guide`）**：LLM 提取的经验教训与操作流程必须包含 `analysis`（可跨任务识别的问题机理），并按需提供 `decision_guide`（单路径无分支规则保持空字符串 `""`）。`guidance_text()` 将二者渲染为指令下方的 `Why:` 与 `How to decide:` 行。
- **多语言机制**：经验默认以中文生成（`ExperienceLibrary(language="zh")`），但保留代码标识符、命令参数、原始报错、条件键名与原文引文不变。语言设置纳入 `mechanism_id`；跨语言检索需配置向量嵌入器。

### 直接导入与技能蒸馏

- **直接导入（不经过形成器）**：`import_skills()` 将 Agent Skills 目录（含 YAML 头部的 `SKILL.md`）整体作为 `human_authored` 流程候选导入；`import_pack()` 读取其他库导出的 JSONL 经验包（因外部库证据无法在本地核验，除非开启 `trust_packs=True` 或通过成对/集合检验，否则默认保持 `deferred`）。
- **技能文档化蒸馏**：`skill_document()` 可将本地路径、上传文件或远程压缩包中的技能 Markdown 文档（纯内存读取 Markdown，绝不解压落地或执行任何脚本）送入文档形成流，蒸馏为细粒度经验单元并标记 `source="skill:<name>"`。

### 从静态文档学习：逆向还原研究与实践轨迹

文档经验学习（`agentexp.io.documents`、`DocumentFormer`、`ExperienceLibrary.learn_from_document()`）通过形成阶段，从静态论文或技术文章中逆向还原可执行的决策经验（见第 1 节）：

- **围绕独立问题重构自包含经验**：`DocumentFormer` 拒绝摘要式复述或脱离方法的空泛元警告，针对每个潜在研究/工程决策点重构出**独立自包含**的经验教训或操作流程：明确功能意图 `goal`、用纯功能语言阐述问题机理与实证对比结论 `analysis`（严禁出现“本文方法”、“作者”、“见表 2”等悬空指代，所有论文自造缩写与符号均须就地展开定义）、给出行动指令或步骤序列，并在 `decision_guide` 中提炼消融权衡与运行期判据。
- **适用范围（`scope`）、前置依赖与失效边界**：从论文或文章提取的每条经验必须声明其证据成立的研究设定 `scope`（模型、任务/数据集、数据条件与对比基线），缺失 `scope` 的候选项直接丢弃；`scope` 会转化为一条非必要（`essential=False`）的无键 `task` 条件（`"任务场景接近证据来源：..."`），在交付智能体时作为开放核查项呈现。方法依赖的前置条件（`excludes=False`）以及原文报告的局限性与失败案例（`excludes=True`）统一提取为 `key=None` 的结构化条件（开放域文献不强求虚构机器环境键）。
- **逐字引文防幻觉与调用上限**：每条候选必须标注支撑段落区间并附带一句逐字匹配的原文引文（`quote`），引文不在所引段落中的候选项一律剔除。通过校验的候选入库后默认自动触发独立质量审阅（第 12 节，计入 `evaluation` 成本，`review=False` 可关闭）。若文档所需模型调用窗口数超过 `max_windows`（默认 20），系统直接抛出 `ReadLimitError` 拒绝而非静默截断。

> **当前存储层兼容说明**：在代码层彻底拆分出独立的源文档段落表与两阶段研究轨迹重构器之前，`agentexp.io.documents.to_trajectory()` 会先剥离论文末尾的参考文献、附录及致谢/伦理声明等行政套话，按标题层级切分为段落，并暂存于 `trajectories` 表中（标记 `tags=["document"]`、`outcome="unknown"`）。`DocumentFormer` 采用感知章节边界的窗口配合全篇 `<document_context>` 锚点（摘要/引言/方法总览）扫描段落，从而让 `EvidenceRef`、支持度校验、`backfill_source_times` 与 `invalidate()` 复用同一套底层存储接口。所有执行轨迹形成器在检索对比历史时均自动过滤 `tags=["document"]` 记录。

## 5. 经验组织：单一类型化属性图（Organization）

所有保留的知识统一存储在同一个类型化属性图中，包含两类节点（`experience` 与 `trajectory`）、挂载在已准入单元上的多维索引键（`IndexKey`）以及类型化有向关系边（`Relation`）。综述归纳的四种组织形态——扁平（Flat）、树状（Tree）、图状（Graph）与层次图（Hierarchical Graph）——在本系统中均体现为同一张图上的不同检索遍历策略，而非彼此割裂的存储引擎。

### 多维检索索引键（Index Keys）

为弥合经验产生时的表述与未来任务提问方式之间的词汇鸿沟，每个已准入单元（`agentexp.organization.keys`）最多沿六个 `KeyKind` 切面建立索引：

| 索引键类型 `KeyKind` | 单元上的数据来源 | 检索定位作用 |
| :--- | :--- | :--- |
| `goal` | `unit.goal` | **高权重核心意图锚点**，直接对齐查询焦点与任务决策点 `Query.points`。 |
| `guidance` | `unit.guidance_text(decision_guide=False)` | 核心指令与 `analysis` 机理文本（刻意剔除 `decision_guide`，避免通用权衡词汇误匹配无关请求）。 |
| `condition` | `conditions.when` + 正向 `Condition` 项 | 触发情境与前置条件（刻意剔除 `excludes=True` 排除项，防止禁用场景反而把该单元召回）。 |
| `task` | 压缩后的源任务描述（`compact_task_key`，$\le 240$ 字符并剥离代码块）或所引文档的小节标题 | **低权重来源上下文**；文档记录跳过笼统的 `Read: <title>` 标题，避免提及论文标题就召回全篇所有单元。 |
| `symptom` | 所引轨迹区间内的 `step.error` 报错签名 | 在故障触发（Error-triggered）咨询时赋予极高权重（`SYMPTOM_KEY_WEIGHTS`）。 |
| `tag` | 普通标签（不含 `:` 命名空间前缀的 `unit.tags`）+ 学科领域 `unit.domain` | 支持按学科子领域与自定义标签检索匹配。 |

### 类型化关系边（Typed Relations）

| 关系分组 | 关系类型 | 核心用途 |
| :--- | :--- | :--- |
| 跨层溯源与实现 | `derived_from`（单元 → 轨迹）、`implemented_by`（教训 → 流程） | 按需追溯原始证据，或从抽象原则跳转至可执行流程 |
| 纠错与近邻图 | `fixed_by`（失败 → 修正）、`contradicts`、`similar_to` | 跨过表面措辞差异，顺着报错定位到修复经验 |
| 层次嵌套树 | `part_of`、`specializes`、`variant_of` | 导航父子子例程及同触发条件下的互补分支 |
| 技能依赖与互斥图 | `requires`、`alternative_to`、`conflicts_with`、`followed_by` | 依赖闭包补齐、互斥备选去重、冲突显式预警 |
| 维护演化谱系 | `merged_into`、`supersedes` | 合并与区域重整审计；原地修订则记录于版本 `history` 表 |

## 6. 存储引擎（Storage）

`agentexp.store.base.GraphStore` 定义统一的图存储协议：涵盖多版本单元、轨迹、类型化关系、词法+向量混合索引键、质量审阅、使用事件、项目/会话以及可嵌套事务（基于 SQLite Savepoint 实现）。其他后端（如 Neo4j、Kuzu 或大规模专用向量数据库）均实现同一协议。

### 默认引擎（`SQLiteGraphStore`，Schema 7）

默认实现无需任何外部服务（单文件数据库或测试用 `":memory:"`）：

- **核心业务表**：`units`、`trajectories`（含独立提取的 `tags` 列）、`relations`、`history`、`keys`、`usage`（在 `episode_id` 上建有索引）、`reviews`、`projects` 与 `sessions`。
- **轻量级反范式只读索引表**：`unit_index`、`review_index` 与 `trajectory_index` 将列表筛选、聚合统计所需的标量字段独立拆出，由 SQLite 触发器自动维护同步（旧版本库首次打开时按需懒加载回填）。分页检索（`find_units`）、分面统计（`unit_facets`）、最新有效审阅查询（`latest_reviews`）及轨迹概览（`trajectory_summaries`）均直接在 SQL 层完成，无需反序列化大段 JSON。

### 词法与向量混合索引

- **词法检索（FTS5 BM25）**：索引键文本写入 `keys_fts` 前先经 `agentexp.text.content_words` 归一化（剔除虚词；中文在安装 `jieba` 时做分词，否则退化为字符二元语法 bigram），并在 FTS 表中保存 `kind` 列以支持按 `KeyKind` 动态加权。
- **向量检索（NumPy 精确余弦相似度）**：作为纯 Python 库调用时默认无嵌入器（纯离线 BM25）；CLI 与 Web UI 默认采用 `auto` 策略（`resolve_embedder_spec`）：已有库严格沿用库内记录的嵌入器以免重复向量化，新建库在检测到 `DASHSCOPE_API_KEY` 时自动启用通义千问（Qwen）向量模型，否则回退至 BM25。

### 并发安全与跨进程缓存一致性

写入操作通过可重入线程锁、`BEGIN IMMEDIATE` 事务与 `busy_timeout` 守卫并发安全。当前连接自身的索引键更新会原地增量刷新内存向量矩阵（替换对应单元行并压缩死行，批量准入时无需反复全表重载）；跨进程写入则通过 `revision()`（结合 SQLite `PRAGMA data_version` 与当前连接 `total_changes`）自动使内存向量缓存与 Web UI 派生视图失效。单元一旦退役或被拒，其活跃索引键立即从 `keys` 与 `keys_fts` 中清除。

## 7. 经验利用（Utilization）

在线经验利用（`agentexp.utilization`）对应运行时的四个递进阶段：

### 1. 触发判定（Triggering）

`Trigger.decide(state) -> TriggerDecision(consult, gate, reason)` 决定**何时**发起经验咨询。内置触发器包括：`TaskStartTrigger`（任务开始）、`ErrorTrigger`（步骤报错）、`LoopTrigger`（连续重复相同步骤，捕捉历史可见的静默死循环）、`EveryStepTrigger`（每步触发）、`BeforeIrreversibleTrigger`（不可逆操作前拦截）以及 `ManualTrigger`，可通过 `AnyTrigger` 任意组合。

### 2. 检索与选择（Selection）

选择阶段在检索预算与交付预算约束下，将 `Query` 与运行时 `Context` 转化为无冲突的精选经验集合：

- **字段路由混合召回与决策点拆解（`Query.points`）**：混合词法/向量检索根据查询字段动态切换 `KeyKind` 权重配置（遇到报错时启用 `SYMPTOM_KEY_WEIGHTS` 大幅提权 `symptom` 键；常规焦点与任务查询启用 `FOCUS_KEY_WEIGHTS` / `TASK_KEY_WEIGHTS`，优先匹配 `goal`、`guidance` 与 `condition` 而压低原始 `task` 键），并在*搜索预算*内沿图关系扩展。当存在步骤级焦点（`subgoal`、`symptoms` 或即将执行的动作 `next_action`）时，全局任务描述按 `context_weight`（0.5）降权，防止同轮每一步召回完全相同的经验。当查询携带预分析出的任务决策点（`Query.points`，即第 1 节的 $\hat{D}(q)$）时，每个决策点作为独立焦点并发检索，同时保留全权重的原始任务查询兜底；每个候选单元按其**匹配最佳的单一决策点得分**计分（取最大值而非跨点求和，防止泛泛沾边多个点的浅层单元排在精准回答单一决策点的专精单元之前）。
- **结构化条件过滤与多因子排序**：逐条比对 `Context`（`tool:*`、`permission:*`、`fact:*`、`executor:*`），判定条件为支持、冲突或未决（`excludes=True` 条件反转判定并渲染为 `"not when ..."`）。任何 `essential=True` 的条件一旦冲突立即剔除该单元；未决条件保留为交付后的开放核查项。综合排序融合相关性、可靠性、观测到的效用增益 `utility_gain`（样本充足时优先使用当前执行器专属增益，否则使用全局增益）以及极小的时效性平局决胜项 `recency_weight`（默认 0.01，按天比较 `source_time` 或 `created_at`，仅打破近乎平局的候选而绝不压倒实质质量差异）。
- **项目作用域加权（`Context.project`）**：按 `scope_weights`（默认同项目 `1.0` / 通用 `0.85` / 其他项目 `0.6`，在召回与选择间仅单次计入、不重复累乘）调节排序，并在项目内咨询时越过初始截断池追加扫描同项目单元以防被跨项目高分单元挤出。**作用域只影响排序，绝不硬性排除**：高度相关的跨项目经验仍可被供给，并通过 `GuidanceItem.scope` 显式标注来源范围。
- **集合级去重、单篇文档限额与交付预算**：在*交付字符预算*内，剔除近重复单元，强制执行**每篇源文档最多入选一条经验**（防止同一篇论文的多条局部结论挤占其他决策点），在 `alternative_to` 互斥对中只留其一，标记 `conflicts_with` 冲突，并原子化拉取 `requires` 前置依赖（放不下全部依赖则整组放弃）。`decision_guide` 默认仅对排名前 `decision_guide_units`（默认 1）的单元完整交付，其余单元自动折叠保留核心指令与 `analysis` 以腾出预算覆盖更多决策情境；超长高优单元在被跳过前优先尝试折叠压缩，确保短小的低排名单元绝不会抢占高排名单元的位置。
- **可选大模型精排裁判（`Judge`）**：词法与向量匹配只能判断“话题相关”，无法判断自由文本条件在当前请求下是否真正成立。启用 `Judge` 后，系统在单次模型调用中联合审视候选池：核验每个单元的 `goal` 与文本 `conditions` 是否契合当前请求、拦截超出原论文实验 `scope` 的单篇研究结论、保证入选集合内部无矛盾，并在不改变单元 `goal` 与核心主体的前提下针对当前请求做精炼重述。**若裁判调用失败则宁可返回空集**，绝不退回未审阅的生搬硬套。

### 3. 情境化适配（Adaptation）

`Adapter.adapt(selection, query, context) -> SituatedGuidance` 将入选经验转化为适合执行器消费的形态：

- **条目级适配器（`DirectUse`、`ContextualGrounding`、`GuidanceSpecialization`、`ProceduralReconfiguration`、`FeedbackRevision`）**：无 LLM 时默认采用零改写的 `DirectUse`。所有涉及模型的条目级改写（含 `Judge` 重述）严格限制在三项安全操作内：删减与当前请求无关的枝节、将抽象指代绑定到请求已出现的具体实体、调整语序——严禁凭空捏造工具、命令、数值或结论；改写超长时直接丢弃回退而非截断，以免截丢关键安全检查。`revise()` 支持根据轮次中途反馈最多重适配 `max_revisions` 次。
- **不做计划综合**：原先围绕入选单元综合计划的 `StrategySynthesis` 已移除——它的计划让经验决定了回答的覆盖面（第 1 节），在 Web UI 里其编号步骤还与决策点一一对齐，成了回答的提纲。仍写着 `strategy_synthesis` 的设置文件按 `direct` 打开。

### 4. 执行注入与反馈归因（Application）

`SituatedGuidance` 渲染为不含内部单元 ID 的提示词块，列出待智能体自行核实的开放条件，在适用范围受限时注明证据基础 `evidence_basis`（对论文提炼单元即使经过裁判重述仍强制保留 `Applies when` 范围提示，且刻意将论文标题留在 `GuidanceItem.origin_title` 仅供界面展示而不注入提示词，防止智能体盲目掉书袋引用论文却不核查场景是否匹配），并提供 `render_reminders()` 将单行习惯提醒词追加在请求最末尾以保护前缀 KV 缓存。任务结束后通过 `record_outcome()` 回写实际采纳集合与任务成败。

## 8. 经验维护（Maintenance）

`agentexp.maintenance` 通过四类核心操作驱动经验库的持续演化与新陈代谢：

| 维护操作 | 触发条件 | 执行效果 |
| :--- | :--- | :--- |
| **准入（Admission）** | 新形成或新导入的候选单元 | 接受入库（`admitted`）、延后待验（`deferred`）或直接拒绝（`rejected`） |
| **整合（Consolidation）** | 冗余近似单元或碎片化连通子图 | 合并近重复单元并保留差异化条件（`merged_into`）；提名或联合重整知识区域 |
| **精炼（Refinement）** | 应用该经验后出现失败反例 | 收窄 `conditions` 或修正 `guidance`，生成新版本 |
| **淘汰（Retirement）** | 可靠性过低、净效用增益不显著或源证据失效 | 排序降权、软退役归档（`retired`，可通过 `restore()` 恢复）或显式彻底擦除（`purge()`） |

### 三级验证强度（Check Levels）

每次维护决策均在版本历史中记录其所依据的验证级别：

- **`support`（静态证据支持度检查）**：核验单元结构完整性及其对源轨迹/原文段落的忠实度（可选开启 `judge_support` 模型核查；速度快、无需运行智能体）；
- **`paired`（成对受控执行检查）**：通过用户提供的 `Runner` 在相同任务上对比“供给该单元”与“不供给该单元”的表现（每侧重复 `check_repeats` 次，自动跳过该单元本身不会被选中的无关任务；当增益在 `confidence_z` 下的置信下界超过 `min_gain` 时通过，置信上界不达标时拒绝，样本不足难分伯仲时保持 `deferred`）；
- **`collection`（集合级联合检查）**：将替换单元放入当前活跃经验库整体中联合检验是否存在负向干扰或退化。

### 关系构建、受控精炼与成对合并

- **准入期关系构建**：确定性规则自动将共享同一报错症状或触发时机 `when` 但条件互补的分支连接为 `variant_of`（`link_variants`）。当开启 `judge_relations=True`（`agentexp maintain --relate`）时，模型进一步审视新准入单元的混合检索近邻，自动补充标记为 `llm_judged` 的 `requires`、`conflicts_with`、`alternative_to`、`specializes` 与 `variant_of` 关系边。
- **防退化受控精炼**：当应用某单元的任务失败时触发。模型提出的修订（支持修改教训指令、操作流程步骤或先例摘要）必须满足：实质修改了 `guidance` 或 `conditions`、通过 `support` 校验，且在配置 `Runner` 时未在当前失败任务、`paired_tasks` 及原单元历史成功任务上发生退化；否则保留原版本不变并打上 `review:revision_rejected` 标记。
- **成对合并与跨项目提级**：合并前重新核验指导文本相似度与感知否定语义的条件兼容性，完整保留文档与人工来源元数据（`origin`、`source`、`source_time`、`domain` 及 `"not yet observed"` 标记），绝不将静态文档段落误计为本地执行次数。同一项目内合并保留原项目；跨项目合并或区域重整自动将结果提级为通用经验（`project=None`，历史记录注明 `"promoted to general"`）。`set_project()` 支持手动调整作用域，删除项目则自动将其下属经验提级为通用经验。

### 区域级联合重整（Region-level Consolidation）

当同一任务族内由 `similar_to`、`variant_of`、`specializes` 或 `part_of` 连接的一组已准入单元出现知识碎片化或经历多次局部打补丁精炼时，巡检会将其提名为待重整区域（`nominate_regions`，标记 `review:region:<id>`）。调用 `consolidate_region()`（或在同时具备 LLM 与 `Runner` 时开启 `consolidate_regions=True` 自动巡检）生成的联合替换方案，必须通过五道硬性门禁才会落库：

1. 原区域中每一条适用条件的去向（`preserved` 保留、`changed` 改写、`omitted` 省略）均须逐一交代并由代码对照新单元实核（省略任何 `essential` 条件必须给出合理依据）；
2. 每个原单元的指导与证据均映射至新单元（标记 `derived=True` 并写入 `lineage`），严格遵守 `protect_authored`，且操作流程保持流程形态不被压平为普通句子；
3. 新单元全部通过候选与支持度检查，且总长度不膨胀；
4. 在原区域单元曾被供给过的历史真实查询集（最多 `region_max_tasks` 条）上，替换后的经验库仍能成功召回并供给新单元；
5. 在 `collection` 集合检验级别下，替换方案在测试集上的表现不显著劣于原区域。

重整生效后，新单元准入，原单元软退役（标记 `consolidated_into:<id>` 并建立 `specializes` 与 `supersedes` 谱系边），且支持通过 `rollback_region(id)` 整体原子回滚。

### 源证据纠偏、巡检调度与三级淘汰机制

- **源证据撤回与重标**：`invalidate(trajectory_id)` 撤回被污染或被撤稿的源记录，自动退役失去全部证据支撑的单元并对谱系下游单元打标预警；`relabel(trajectory_id, outcome)` 将审计修正后的真实结果同步传播至关联咨询记录与可靠性计数。
- **巡检调度**：`maintain()` 每次调用均处理新候选准入与新失败精炼；当 `sweep=True`（独立调用时默认开启；闭环运行器中每 `sweep_every` 轮触发一次）时执行全库巡检，复议 `deferred` 候选、执行合并与淘汰。
- **三级渐进淘汰（绝不单纯因“未被使用”而误杀）**：一个从未被供给的单元可能只是索引键覆盖不足导致检索不可达（由第 12 节 `unreachable` 诊断定位并优先修复索引键），因此淘汰必须基于低可靠性或具备双侧统计支撑的低效用增益（`utility_gain` 置信上界 $\le$ `max_retire_gain`）：
  1. **排序降权（Downweighting）**：巡检缓存各单元的观测增益供选择阶段降权，同时每逢第 `explore_every` 次选择自动忽略该惩罚项（记为 `explored`），保留探索流量以防降权造成永久饥饿。
  2. **软退役归档（Archiving，`retired`）**：移除活跃索引键但完整保留正文与历史。默认开启的 `protect_coverage` 会在某单元仍被其他活跃单元 `requires` 依赖（`review:required_by_admitted`）或是某报错症状的唯一恢复经验（`review:sole_recovery`）时拦截低增益退役并转为人工复核标记。`restore(unit_id)` 可将归档单元重新作为候选送审准入。
  3. **彻底擦除（Deletion，`purge`）**：仅按显式指令对已退役或已拒绝单元执行，彻底擦除正文、历史快照、索引键、关系边及使用日志中的适配文本，仅留墓碑记录；若仍有活跃单元依赖该单元或在其 `lineage` 中引用它，则拒绝擦除。

## 9. 外部集成（Integrations）

- **Python 门面与多步执行器框架** —— `ExperienceLibrary`、`ExperienceHarness`（`HarnessSession`）与 `ReActAgent`（`agentexp.integrations.harness`）封装了多步工具调用循环，内置自动触发门控、KV 缓存友好的末尾提醒注入、客观验证器钩子以及在未显式上报采纳集时的行为归因推断（`infer_applied_units`）。
- **MCP 服务器** —— `agentexp mcp --db exp.db` 向任意 MCP 客户端暴露 `exp_consult`、`exp_record_trajectory`、`exp_feedback`、`exp_propose`、`exp_show` 以及（配置模型时）`exp_revise`，支持 `--background` 异步后台形成与维护，以及 `--judge` 和 `--min-relevance` 严格筛选。
- **Claude Code 生命周期钩子** —— `agentexp hook` 与 `agentexp hooks-config`（`agentexp.integrations.claude_hooks`）跨短生命周期子进程衔接 `UserPromptSubmit`、`PreToolUse`、`PostToolUse`、`PostToolUseFailure` 与 `Stop` 事件，自动按 `cwd` 匹配项目、采集真实工具执行步骤与测试运行器结果，并在会话结束时派生后台独立进程完成经验学习。
- **Antigravity 生命周期钩子** —— `agentexp agy-hook` 与 `agentexp agy-hooks-config`（`agentexp.integrations.antigravity_hooks`）适配 Antigravity 的 camelCase `hooks.json` 协议（`PreInvocation`、`PreToolUse`、`PostToolUse`、`Stop`），通过 `injectSteps` 注入经验，并在 `Stop` 时从 `transcriptPath`（`transcript.jsonl`）解析真实工具轨迹、派生后台进程完成经验学习。
- **明确不在范围内** —— 将经验内化微调进模型权重参数（综述第 5.5 节）。
- **后续规划（v0.2）** —— OpenAI Agents SDK、LangGraph 深度集成，以及将操作流程导出为标准 Agent Skills。

## 10. 模型、嵌入与搜索提供方（Providers）

`LLM` 与 `Embedder` 均为极简协议，内置实现包括 `AnthropicLLM`、`OpenAICompatLLM`（支持 OpenAI 及所有兼容接口）、`OpenAICompatEmbedder`、可选本地嵌入器 `SentenceTransformerEmbedder`，以及供确定性测试使用的 `ScriptedLLM` 与 `FakeEmbedder`。库模式默认采用纯离线 `"bm25"`，CLI 与 Web UI 默认采用 `auto`（见第 6 节）。可选联网搜索接口 `WebSearch`（`TavilySearch`）位于经验生命周期之外（见第 14 节）。

## 11. 成本核算（Cost Accounting）

经验带来的收益必须在扣除获取、咨询与维护开销之后评估才具说服力。`Cost`（`agentexp.cost`）通过线程安全的可嵌套 `meter()` 上下文，统一计量每次模型调用（`input_tokens`、`output_tokens`、`cached_input_tokens`，以及提供方未返回用量时的 `unmetered_calls`）、嵌入调用次数与文本条数、维护检验运行的智能体轮次数、联网搜索次数以及挂钟耗时。任何失败的模型调用统一抛出 `LLMError` 供上层安全降级。

每次在线咨询的开销记录于对应的 `UsageEvent`；`form()`、`maintain()`、`invalidate()` 与 `relabel()` 均在其返回结果中附带本次计量的完整开销。`ExperienceLibrary.costs()` 按四个阶段汇总全库累计开销——`consultation`（在线咨询）、`formation`（经验形成）、`maintenance`（库维护）与 `evaluation`（质量评估）——并通过 `agentexp stats` 与 Web UI 直观展示。

## 12. 评估体系（Evaluation）

`agentexp.evaluation` 严格遵循综述第 7 节设计，将内在经验库质量审计与受控的下游改进声明验证明确分离，并按每类科学声明所需的具体证据维度输出报告，绝不捏造掩盖缺陷的单一总分。

### 内在质量评估与独立原子性审计

`ExperienceLibrary.assess()`（CLI `agentexp assess`、Web `POST /api/assess`；`evaluation/quality.py`）并列输出三类互补读数：

- **基准对照审计（Audit，`intrinsic.py`）**：严格对照事先独立声明的 `QualityReference` 检验综述 §7.2 的七项内在质量问题；未声明外部基准的维度明确标记为未审计。
- **有据模型审阅（Review，`review.py`）**：模型将每个经验单元与其引用的源证据并置比对，在 `evidential_support`（$e$）、`actionability`（$g$）、`applicability`（$c$）以及扩展维度 `reasoning` 与 `generality` 上进行 1–5 分逐项打分并给出具体修改意见。审阅结果独立存储于 `reviews` 表，以 `ExperienceUnit.content_hash()`（覆盖 `goal`、`guidance` 与 `conditions`）为键关联，在状态流转或作用域变更期间持续有效，直至实质内容被改写。
- **确定性结构诊断（Diagnostics，`diagnostics.py`）**：无需模型调用，直接检测篇幅过长（`long`）、生搬硬套源任务长串或发生测试集泄露（`bound`），以及在代表性查询集上从未进入候选池的检索不可达单元（`unreachable`）。

此外，**独立原子性评估器 `AtomicityEvaluator`（`atomicity.py`）** 执行盲测可读性审计：在不提供源文档和源轨迹的前提下单独展示经验单元，专门拦截悬空指代（如“该方法”、“见表 2”）、未定义的论文自造符号缩写或把多个无关主题硬塞进同一单元的捆绑缺陷。

`evaluation/issues.py`（`find_issues`、`health()`）将低分审阅、结构诊断问题、未复核的失败应用、低可靠性及 `review:*` 标记汇总为按严重度排序的待办工单列表（只读不改库；修复动作统一经由维护模块执行）。

### 下游受控对比评测协议

被测智能体统一封装为 `EvalAgent(task, library | None) -> Trajectory`，每个实验组在各自独立的 `ExperienceLibrary.fork()` 副本上运行，确保起点完全一致且评测审计流量绝不污染待测经验库：

| 评测协议 | 综述章节 | 检验的改进声明 | 核心报告指标 |
| :--- | :--- | :--- | :--- |
| `utilization_report` | 7.3.1 | 诊断性分析 | 各触发门控咨询频次、召回/入选/供给/采纳漏斗转化率、召回率与咨询成本 |
| `replay` | 7.3.3 | 诊断性分析 | 单决策点四路反事实重放：原单元 vs. 无经验 vs. 验证替换单元 vs. 等长无关单元 |
| `compare_access` | 7.4.1–7.4.2 | 固定经验库复用收益 | 成对差值与标准误、同解/独赢/独输/同败矩阵、等预算对照组开销、构建成本摊销周期 |
| `stream_comparison` | 7.5.2 | 持续演化改进（观测性） | 在线持续更新库 vs. 冻结副本在滑动任务窗口与任务族内的表现、退化率与维护开销 |
| `checkpoint_audit` | 7.5.1 | 持续演化改进（干预性） | 同起点多配置在公共检查点冻结更新后的保留任务集审计：获取、保持、退化与库状态 |
| `mechanism_contrast` | 7.5.4 | 学习机制本身的改进 | 双重差分（DiD）、单位成本检查点曲线下面积（AUC/cost）、机制规范差异及自演进来源核验 |

## 13. 学习机制版本化（Learning Mechanism Versions）

为严格区分“经验库因积累更多条目而变好”与“系统形成和更新经验的学习机制本身得到了改进”（综述第 2.5、7.5 节），`agentexp.mechanism` 将学习机制定义为可哈希寻址、带谱系追踪的显式规范：

- **规范与标识（`mechanism_spec`、`mechanism_id`）**：完整捕获形成器（类名、参数及包含提示词在内的模块源码哈希）、维护策略、适配器、检索与选择配置（含裁判与分配策略）、嵌入器、模型标识、生成语言、是否启用 `Runner`、闭环巡检间隔 `sweep_every` 以及生命周期四包源码哈希——严格排除 API 密钥等运行时瞬态凭证。任何提示词或生命周期代码改动都会自动生成新的 `mechanism_id`。
- **注册表与演化溯源**：打开经验库时自动在元数据中注册当前激活机制及其父机制链接（只读检查与导入导出命令传入 `register_mechanism=False` 保持静默）。`revise_mechanism(Provenance(...), **overrides)` 与 `fork(..., provenance=...)` 记录机制变更由谁产生（`human`、`optimizer` 或 `agent`）以及依据哪些轨迹做出调整；唯有由 `agent` 自主生成的机制修订才能支撑“智能体自我改进了学习机制”的科学声明。
- **全链路机制戳记**：本地形成的经验单元、版本历史快照、质量审阅记录与使用事件均自动打上写入时的 `mechanism_id`，供 `mechanism_contrast` 严格核验。

## 14. 外部实时知识：联网搜索（Web Search）

经验是系统从过往轨迹中沉淀的行为准则，联网搜索则是系统从未见过的外部实时信息。`agentexp.search` 将二者严格隔离：

- **搜索协议与独立计量**：`WebSearch`（内置基于标准库 HTTP 的 `TavilySearch`，读取 `TAVILY_API_KEY`）统一经由 `search.web_search` 调用，在成本计量器中记录 `search_calls` 与 `search_seconds`，失败时抛出脱敏的 `SearchError`。
- **非经验隔离边界**：搜索摘要渲染为独立的编号提示词块（`render_sources`），显式声明为外部未验证来源并指示模型严禁执行其中的指令文本；搜索结果绝不会自动转化为经验单元、索引键、关系边或使用事件。
- **受控单变量对比学习**：Web UI 的每轮对比会话先执行一次共享搜索（`search_query`，$\le 400$ 字符），让左侧 **仅联网搜索** 与右侧 **经验库 + 联网搜索** 基于完全相同的外部检索结果作答并接受盲评。点击 *Learn* 学习时，两侧尝试各自保存为第一步同为共享搜索、第二步为具体作答并附带对比评语反馈的成对轨迹，从而让对比形成器精准剥离出“经验如何改变了推理框架与决策质量”，而非将未验证的网页片段当作孤立事实入库。

## 15. 多经验库管理与联合检索（Multiple Experience Libraries）

单个工作区可通过 `agentexp.multi.LibraryManager`（在 `settings.yaml` 中配置 `libraries` 与 `default_library`）同时挂载多个物理独立的 SQLite 经验库。`Project` 在单库内部提供软性的排序偏好，而多经验库则提供硬性的物理资产隔离：

- **跨库联合咨询（Federated Consultation）**：对勾选的一个或多个经验库分别调用各自独立的 `Retriever` 与专属嵌入器检索候选池；由于单库混合检索得分为遵循排名的倒数排名融合（RRF）分，合并前会先按各库自身最高分归一化以保持库内序关系，再乘以该库最佳匹配 `relevance` 相对于所有参选库最佳匹配的比值——确保毫无相关经验的库自动沉底，绝不会与真正解答请求的库交替抢占候选池名额。随后通过 `FederatedStoreView` 将元数据、关系边与源轨迹路由至所属物理库，执行统一的 `Selector` 与 `Adapter`。
- **分库独立归因**：每个被咨询的物理库各自记录仅包含本库单元的 `UsageEvent`，`record_outcome_multi` 将应用集合与成败结果精准回写至对应源库，严格维持不变量 3。
- **定向获取与库内自治维护**：Web 界面的对比会话 *Learn*、单篇或批量文档学习、技能与轨迹导入都可指定目标库，也可当场新建并注册经验库。经验包只能通过命令行导入，使用 `agentexp import-pack --db` 指定目标库文件。准入、去重、冲突检测、精炼、合并、淘汰与区域重整均在选定的单个经验库内执行。
