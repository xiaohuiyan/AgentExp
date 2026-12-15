"""Generate independent tasks from a fixed topic grid, without access to library records."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, Field

from agentexp._dotenv import load_env
from agentexp.llm.base import complete_json
from agentexp.llm.specs import llm_from_spec
from agentexp.web.settings import load_settings

TOPICS = [
    "低资源方言转写",
    "代码混合翻译",
    "词典消歧",
    "会议决议归属",
    "跨表推理",
    "方言词形分析",
    "新闻事件去重",
    "多轮指代消解",
    "跨文档证据定位",
    "短视频字幕对齐",
    "长文档翻译",
    "图文检索",
    "标签体系迁移",
    "数据去污染",
    "跨语言生成评测",
    "搜索结果多样性",
    "语音端点检测",
    "代码生成测试",
    "口语纠错",
    "多语分词",
    "客服意图漂移",
    "表格信息抽取",
    "低比特部署",
    "流式标点恢复",
    "摘要事实性",
    "生成偏好标注",
    "语义缓存对话",
    "反事实推理",
    "训练语料采样",
    "口音公平性",
]
KINDS = [
    "低词面重合，用现象描述，不出现领域术语",
    "存在会排除常见方案的硬约束",
    "涉及两个不同的决策变量",
    "关键信息缺失，应说明无法得出唯一结论及需补充的证据",
]
LIBRARIES = ["acl2025", "acl2026", "emnlp2026"]


class Case(BaseModel):
    task: str = Field(min_length=25, max_length=250)
    checkpoints: list[str] = Field(min_length=3, max_length=4)
    violations: list[str] = Field(min_length=1, max_length=2)


class Batch(BaseModel):
    cases: list[Case] = Field(min_length=4, max_length=4)


def freeze(root, settings):
    load_env(settings.parent / ".env")
    config = load_settings(settings)
    llm = llm_from_spec(config.llm_spec)
    dest = root / "holdout"
    dest.mkdir(exist_ok=True)

    def group(i):
        path = dest / f"{i:02}.json"
        if not path.exists():
            prompt = (
                f"围绕{TOPICS[i]}编写四个不同的中文工程决策问题，不依赖论文名字。"
                "每一个都给出可独立核对的技术评分要点和明确禁止的严重错误。"
                "不编造研究数据。不要写答案。按下列四种情境顺序各一条。"
                + json.dumps(KINDS, ensure_ascii=False)
            )
            batch = complete_json(llm, prompt, Batch)
            if not batch:
                raise ValueError(i)
            path.write_text(batch.model_dump_json(), encoding="utf8")
        return Batch.model_validate_json(path.read_text("utf8"))

    rows = []
    with ThreadPoolExecutor(config.llm_max_concurrency) as pool:
        for i, batch in enumerate(pool.map(group, range(len(TOPICS)))):
            for j, c in enumerate(batch.cases):
                rows.append(
                    dict(
                        id=f"new-{i}-{j}",
                        pair=f"topic-{i}",
                        kind=j,
                        library=LIBRARIES[i % 3],
                        **c.model_dump(),
                    )
                )
    if len({r["task"] for r in rows}) != 120:
        raise ValueError("duplicate questions")
    data = json.dumps(rows, ensure_ascii=False, indent=2).encode()
    with (root / "frozen.json").open("xb") as out:
        out.write(data)
    (root / "frozen.sha256").write_text(hashlib.sha256(data).hexdigest(), encoding="ascii")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("copies", type=Path)
    ap.add_argument("settings", type=Path)
    args = ap.parse_args()
    freeze(args.copies, args.settings)
