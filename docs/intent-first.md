# 意图、共享决策点与单次作答

意图优先检索默认关闭。库格式升级与切换检索策略是两项独立操作。

## 一条经验回答什么问题

以“离线语音识别，应该怎样设置分块长度”为例。一条经验的 `intent` 可以写成下面这样。

```json
{
  "subject": "离线语音识别",
  "operation": "设置",
  "decision_variable": "分块长度",
  "version": 2
}
```

内存上限、硬件和适用范围属于条件。推荐值和做法属于指导。证据记录来源和依据。共享决策点可以叫“语音识别分块长度的设置”，汇集来自不同论文的经验。“分块重叠量”对应另一个待决策变量。相同主题或旧标签本身不足以证明两个问题可以合并。

- 经验教训、流程和轨迹先例共用 `ExperienceUnit.intent`。生成失败的记录允许待补全。索引中的 `experience_intents` 保存可重建的检索表示。兼容字段 `goal` 可用于旧记录和组织提示。
- `edit_intent` 检查经验版本。意图的实质变更会改变内容摘要，旧评审仍可追溯。来源指纹、表示版本和共享节点名称不参与新摘要。
- `rename_decision_point` 独立检查节点修订号。修改共享名称不会批量改变成员的内容、版本或评审。节点为后续提炼保留来源和成员关系，本次不自动生成跨论文结论。

## 启用方式

```sh
agentexp search "如何设置离线语音识别的分块长度" --db copies/acl2026.db --intent-first
agentexp search "如何设置离线语音识别的分块长度" --db copies/acl2026.db --intent-first --nodes
agentexp mcp --db copies/acl2026.db --intent-first
```

CLI 可用 `--llm` 指定已配置的模型。Web 在设置中开启，或在设置文件顶层写入 `intent_first: true`。SDK 在打开库时传入 `intent_first=True`，沿用与库匹配的向量模型。

```python
from agentexp import ExperienceLibrary

def consult(copy, task, embedder, llm=None):
    with ExperienceLibrary.open(
        copy, embedder=embedder, llm=llm, intent_first=True, register_mechanism=False
    ) as lib:
        inspection = lib.inspect(task)
        return inspection.query.plan, inspection.guidance.render()
```

1. 查询只读取任务。简单请求、没有模型或上游已提供计划时跳过额外提取。复杂请求最多增加一次模型调用，抽取最多四项决策需求。约束必须能在原文中找到。解析失败或超时直接用原文检索。OpenAI 兼容客户端的规划请求设置 8 秒超时、关闭重试。其他客户端沿用各自的超时配置。
2. 原文和有效需求共同参与检索。成员向量按意图 45%、适用条件 25%、指导 30% 融合。共享节点提供扩展和 15% 的辅助分数。再结合词面命中、项目范围和适用性，在本地排序。节点结果由命中成员聚合。
3. 选择时处理已知条件冲突、依赖、互斥、需求覆盖与重复证据，遵守经验数量和字符预算。没有可供使用的经验时允许空包。多库保留库标识。选择阶段禁用模型裁决、改写和二次检索。
4. Web 可并行执行联网搜索和需求提取。每个作答分支只生成一次最终答案。在线检索不读取初答、假想答案或评分规则。诊断用的离线盲评独立运行。

### 动态选择

意图优先路径启用动态选择。SDK 可通过 `selector_options={"dynamic_selection": False}` 复现此前的互补选择。常规检索保持原有设置。

- 先检查已知的工具、权限、事实和执行环境。对于自由文本，只排除明确匹配的排除条件，以及明确要求联网但任务必须离线的情况。仍然无法验证的必要运行条件会降低得分并保留给使用者核对。不能把这一步当成通用约束求解器。
- 在成员的向量相似度之外，检查原任务、决策变量、正向条件与需求之间的词面匹配。若只有规划后的表达匹配，降低得分。只有词面索引时改用正向条件、对象和意图的覆盖程度。节点名称不能单独证明某条经验适用。
- 候选首先需要达到最低支持分。选择下一条时，优先覆盖尚未涉及的决策需求，对同源证据、没有新匹配内容的候选和已占用的名额扣分。如果剩余候选都达不到门槛，立即停止。必需依赖按组检查，数量和字符预算仍然生效。
- `selector_options={"min_support": 0.675}` 是本轮使用的门槛，基于开发集和当前嵌入模型选取。分数不是概率，切换模型或任务类型后应重新检查。用 `lib.inspect(task).selection.excluded` 查看被过滤的经验及原因。

## 从第 10 版升级副本

使用新目录保存副本，保留原库与原版应用。所有涉及写入的命令都指向副本。旧版本程序可能回写旧版格式，不能与新版交替打开升级后的文件。

```sh
python examples/intent_eval/snapshot.py library/acl2026.db copies/acl2026.db
agentexp upgrade-intents copies/acl2026.db --dry-run --expected-model aliyun:qwen3.7-text-embedding
agentexp upgrade-intents copies/acl2026.db --apply --expected-model aliyun:qwen3.7-text-embedding
agentexp upgrade-intents copies/acl2026.db --apply --expected-model aliyun:qwen3.7-text-embedding
```

按实际库的 `embedder` 替换示例值。快照采用 SQLite backup，包含已提交的 WAL 内容，目标文件必须尚不存在。打开第 10 版库不会自动执行全库意图提升。预检用只读连接，核对模型、指纹、向量、全文索引记录和外键。没有错误后再执行写入。每 500 行提交一批，失败可能已提交部分有效行，修复后在同一副本上重跑。只有无失败项时才完成版本标记。第二次执行应显示第 11 版，失败为空且没有再次提升记录。

已验证的旧投影可以直接提升，无需重新调用模型。只重绑与旧内容摘要一致的评审，保留历史记录和经验版本。另存提升时的意图以便以后恢复该版本。若需要整库回退，停用升级后的副本，重新使用升级前保留的库和匹配的应用版本。

缺少有效意图时可用 `agentexp prepare-intents --db copies/acl2026.db --llm MODEL --apply` 离线补齐。此命令可能调用模型并产生费用，预演也可能调用模型。默认只处理已准入经验。显式加入 `--include-inactive` 可处理非活跃记录，仍不为非活跃记录建立检索向量。补齐后重跑预检。格式校验通过不代表内容已经过人工复核。

## 评测

[首次评测](intent-first-evaluation.md)记录静态互补选择的结果。[动态选择对照](dynamic-selection-evaluation.md)比较无经验、原互补选择与动态选择。[复现步骤](../examples/intent_eval/README.md)列出了数据、消融组和验收规则。
