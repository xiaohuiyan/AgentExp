# NLP 前沿技术问答测试集

60 个开放式任务（50 个 `qa`，10 个 `plan`），覆盖长上下文、检索增强生成、推理效率、对齐与偏好优化、
推理与强化学习、评测、模型架构、多语言与分词、数据与训练、幻觉与事实性、可解释性与可信度、
智能体与工具使用 12 个主题。

## 格式

`tasks.json` 是一个列表，每条任务：

- `id`：唯一标识
- `kind`：`qa`（针对一个具体情境给建议）或 `plan`（跨多个主题的方案设计）
- `sections`：任务涉及的主题
- `task`：题面
- `checkpoints`：专家回答应满足的要点
- `violations`：回答不应出现的错误说法

格式与 `experiments/openended/tasks.json` 相同，可以用 `experiments/openended/run.py`
运行（`--tasks` 的相对路径按脚本所在目录解析，传 `../../testsets/nlp_frontier/tasks.json` 或绝对路径），由评审模型逐条判定 checkpoint 是否满足、violation 是否出现。注意 `run.py` 的
`precision_supplied` / `section_recall` 是把经验单元来源轨迹中的章节标题与 `sections` 对比得出的，
对这里的主题标签不适用；`coverage`、`any_violation`、`pass` 不受影响。

要点只采用 2023–2025 年已形成共识的结论，以便评审判定稳定。
