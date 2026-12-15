# 意图检索评测

在仓库根目录运行。按[升级步骤](../../docs/intent-first.md)为三份原库分别创建第 11 版副本。目录需已有 `acl2025.db`、`acl2026.db`、`emnlp2026.db`，并将每份副本第二次执行 `upgrade-intents --apply` 的 JSON 输出以 UTF-8 保存到同名 `.repeat.json` 文件。

## 离线回放

```sh
python examples/intent_eval/audit.py copies originals transfer_probes
python examples/intent_eval/replay.py copies recorded_queries --baseline
python examples/intent_eval/replay.py copies recorded_queries
```

- `audit.py` 在只读连接上对比原库与升级副本，检查完整性、关系、成员、证据、历史、提升快照和当前评审身份。在副本上补齐派生索引。省略第三个参数可以只做迁移核对。
- 迁移探针来自此前的两份 2026 年库。每库的 `<库名>-transfer.csv` 需包含 `ref,node,field`，分别指经验、节点和查询字段。固定 1024 维，排除同来源经验，按其他来源的成员最大分聚合。节点标签沿用原库，可能包含来源信息。
- 录制目录需要 `<库名>/expanded.json` 和 `<库名>/search/000.json` 到 `319.json`。前者每组含 `queries,ids,nodes`，后者含对应原文 `q` 和向量 `vector`。两种表达共用同组标签。复用录制向量，无模型规划、裁决或答案生成。每条查询最多取 60 条经验，再按成员排序聚合节点。Recall@10 按命中目标数除以目标总数计算，MRR 按每条查询的首个命中计算。
- 历史录制、迁移探针、模型配置与数据库均为外部数据。缺少这些数据时仍可运行回答评测，但发布门槛不会通过。

## 回答评测

```sh
python examples/intent_eval/answers.py copies settings.yaml --research
python examples/intent_eval/answers.py copies settings.yaml --arms ABF
python examples/intent_eval/report.py copies
```

回答与盲评会调用配置中的模型，并在本地写入答案、命中 ID、耗时、用量、评分及清单。关闭联网搜索。限制每个回答不超过 300 个汉字的要求写入统一提示。不同分支的生成顺序与盲评展示顺序分开随机化，使用题目 ID 固定随机种子。检索只读题干。盲评单独读取各答案、得分点和禁止项。不要提交本地答案、凭据或数据库。

| 组 | 处理方式 |
|---|---|
| A | 无经验 |
| B | 当前默认检索和设置中配置的选择器 |
| C | 成员意图、条件和指导，无规划或节点扩展 |
| D | C 加按任务复杂度触发的需求提取 |
| E | D 加共享节点辅助与扩展 |
| F | E 加互补证据选择 |
| G | F 加适用性检查和动态选择，允许不提供经验 |

### 动态选择的配对实验

```sh
python examples/intent_eval/answers.py copies settings.yaml --arms AFG
python examples/intent_eval/report.py copies --dynamic
```

这一实验使用独立目录 `dynamic-run` 和文件 `dynamic-summary.json`。A、F、G 均重新作答。F 和 G 共享同题同一份需求提取输出，分别执行检索，核对候选 ID 及顺序一致后再盲评。计量时把共享的规划开销分别计入 F、G 的独立使用成本。A 不接收规划或经验。G 返回空包时仍独立作答，按全量样本计分。`by_supply` 把空包与实际提供经验的子集分开，便于检查随机波动。分组是新策略产生的结果，不代表随机分配。

`tie_empty_sensitivity` 是额外的敏感性分析。若 G 和 A 均无经验，两者使用相同提示，将这部分题目的期望差设为零后重新计算全样本差值与区间。保留原始盲评得分作为主结果。

重复同一命令会从已保存的计划、回答、评分继续。策略或模型变化时应使用新的实验目录。模型服务可能产生不同输出，请使用同轮配对结果。只有 120 道题全部评分、每库 40 题且 G 相对 A 的主题聚类配对 95% 区间下界大于零，报告才将 `improved_vs_no_experience` 设为真。

开发集使用 `testsets/nlp_frontier/tasks.json` 中的 60 题、24 道对照题和 32 道字段题。字段题只有一个由焦点构造的粗粒度检查项。开发集输出放在 `dev-full`。可用 `--per-library 4` 小规模试跑。去掉这个参数后，重复同一命令会继续未完成部分。改变配置或实现后请使用独立输出目录。

独立集使用 [120 道冻结题](../../testsets/intent_retrieval/frozen.json)，包含 30 组主题，每组依次考察低词面重合、硬约束、多变量和证据不足。三个库各分配 40 题。生成时没有输入库内经验。部分题目偏离原计划的 NLP 场景，保留全部题目。输出保存在 `holdout-run`。如果要创建全新的独立集，在新目录中先执行 `python examples/intent_eval/freeze.py copies settings.yaml`，该命令会调用模型。本地冻结文件优先，哈希不符会中止。请勿用重抽样替换已看过结果的题目。

## 判读结果

`summary.json` 报告检查项命中、逐题平均分、禁止项、严重错误、模型调用、用量和端到端耗时。每库前 4 题单列为启动组，其余作为稳态近似值。并发与缓存会影响结果。开发集题目检查项数量不等，逐题平均分与检查项命中率可能不同。独立集以主题为簇，按同题差值进行 10,000 次配对 bootstrap，随机种子为 20261215。

脚本只给出验收结论，不会更改产品设置。需要三库审计通过、样本完整、节点和经验 Recall@10 分别相对默认下降不超过 1 个百分点，且 F 相对 B 的分差区间下界高于零，相对 A 不低于负 1 个百分点。还要没有相对 A 或 B 新增的严重错误，禁止项不增加，在线模型调用不超过两次，用量可计量，token 总数和延迟分位数不高于 B。自动评分不能替代领域专家裁决。
