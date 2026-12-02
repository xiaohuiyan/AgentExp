"""Utilization: Utilize(R_k, q_k, h_{k,<=t}) -> A_{k,t}, in four steps: triggering,
selection (retrieval, then filtering and set construction), adaptation, and application."""

from agentexp.utilization.adaptation import (
    Adapter,
    ContextualGrounding,
    DirectUse,
    FeedbackRevision,
    GuidanceItem,
    GuidanceSpecialization,
    ProceduralReconfiguration,
    SituatedGuidance,
)
from agentexp.utilization.context import Context, Query
from agentexp.utilization.judge import Judge
from agentexp.utilization.retrieval import Candidate, Retriever
from agentexp.utilization.selection import (
    ApplicabilityChecker,
    ConditionCheck,
    JudgeError,
    Selected,
    Selection,
    Selector,
)
from agentexp.utilization.triggers import (
    AnyTrigger,
    BeforeIrreversibleTrigger,
    ErrorTrigger,
    EveryStepTrigger,
    ManualTrigger,
    TaskStartTrigger,
    Trigger,
    TriggerDecision,
    TriggerState,
    default_trigger,
)
from agentexp.utilization.usage import (
    StratumGain,
    UtilityEstimate,
    UtilityGain,
    usage_counts,
    utility,
    utility_gain,
)

__all__ = [
    "Adapter",
    "AnyTrigger",
    "ApplicabilityChecker",
    "BeforeIrreversibleTrigger",
    "Candidate",
    "ConditionCheck",
    "Context",
    "ContextualGrounding",
    "DirectUse",
    "ErrorTrigger",
    "EveryStepTrigger",
    "FeedbackRevision",
    "GuidanceItem",
    "GuidanceSpecialization",
    "Judge",
    "JudgeError",
    "ManualTrigger",
    "ProceduralReconfiguration",
    "Query",
    "Retriever",
    "Selected",
    "Selection",
    "Selector",
    "SituatedGuidance",
    "TaskStartTrigger",
    "Trigger",
    "TriggerDecision",
    "TriggerState",
    "StratumGain",
    "UtilityEstimate",
    "UtilityGain",
    "default_trigger",
    "usage_counts",
    "utility",
    "utility_gain",
]
