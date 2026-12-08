"""Storage protocol. One typed property graph holds trajectories, experience units, and the
relations among them; index keys are the access points that retrieval matches against."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from agentexp.model import (
    CheckLevel,
    ExperienceUnit,
    Form,
    HistoryRecord,
    Origin,
    Project,
    Relation,
    RelationType,
    Review,
    Session,
    Status,
    Trajectory,
    UsageEvent,
)

KeyKind = Literal["task", "condition", "symptom", "guidance", "tag"]
Direction = Literal["out", "in", "both"]


class IndexKey(BaseModel):
    """An access point for a unit: a task description, an applicability condition, an observable
    symptom such as an error signature, or the guidance text itself."""

    kind: KeyKind
    text: str
    vector: list[float] | None = Field(default=None, repr=False)


class GraphStore(Protocol):
    mechanism_id: str | None
    """The learning mechanism stamped on the history records this store writes; set by the
    library that opens it."""

    # units
    def put_unit(
        self,
        unit: ExperienceUnit,
        *,
        operation: str = "insert",
        check_level: CheckLevel = "none",
        reason: str = "",
    ) -> ExperienceUnit: ...

    def update_unit(
        self,
        unit: ExperienceUnit,
        *,
        operation: str,
        check_level: CheckLevel = "none",
        reason: str = "",
    ) -> ExperienceUnit: ...

    def get_unit(self, unit_id: str) -> ExperienceUnit | None: ...

    def purge_unit(self, unit_id: str, reason: str) -> HistoryRecord: ...

    def list_units(
        self,
        *,
        status: Status | Sequence[Status] | None = None,
        form: Form | None = None,
        origin: Origin | None = None,
    ) -> list[ExperienceUnit]: ...

    def history(self, unit_id: str) -> list[HistoryRecord]: ...

    # trajectories
    def put_trajectory(self, trajectory: Trajectory) -> None: ...

    def get_trajectory(self, trajectory_id: str) -> Trajectory | None: ...

    def list_trajectories(self) -> list[Trajectory]: ...

    def trajectory_tags(self, trajectory_ids: Iterable[str]) -> dict[str, list[str]]:
        """The tags of each stored trajectory among ``trajectory_ids`` (missing ones are left
        out), without loading the trajectories themselves."""
        ...

    # relations
    def add_relation(self, relation: Relation) -> None: ...

    def remove_relation(self, relation_id: str) -> None: ...

    def relations(
        self,
        node_id: str,
        *,
        types: Sequence[RelationType] | None = None,
        direction: Direction = "out",
    ) -> list[Relation]: ...

    # index keys
    def put_keys(self, unit_id: str, keys: Sequence[IndexKey]) -> None: ...

    def delete_keys(self, unit_id: str) -> None: ...

    def keys(self, unit_id: str) -> list[IndexKey]: ...

    def search_lexical(
        self,
        text: str,
        *,
        limit: int = 20,
        kind_weights: Mapping[KeyKind, float] | None = None,
    ) -> list[tuple[str, float]]: ...

    def search_vectors(
        self,
        vector: Sequence[float],
        *,
        limit: int = 20,
        kind_weights: Mapping[KeyKind, float] | None = None,
    ) -> list[tuple[str, float]]: ...

    # usage
    def put_usage(self, event: UsageEvent) -> None: ...

    def get_usage(self, usage_id: str) -> UsageEvent | None: ...

    def usage_for(self, unit_id: str) -> list[UsageEvent]: ...

    def usage_for_episode(self, episode_id: str) -> list[UsageEvent]: ...

    def list_usage(self) -> list[UsageEvent]: ...

    # reviews (evaluation records, kept apart from the units they read)
    def put_review(self, review: Review) -> None: ...

    def reviews(self, unit_id: str | None = None) -> list[Review]:
        """Oldest first; all of them without ``unit_id``."""
        ...

    # projects and the web UI's sessions
    def put_project(self, project: Project) -> None: ...

    def get_project(self, project_id: str) -> Project | None: ...

    def list_projects(self) -> list[Project]: ...

    def delete_project(self, project_id: str) -> None: ...

    def put_session(self, session: Session) -> None: ...

    def get_session(self, session_id: str) -> Session | None: ...

    def list_sessions(
        self, *, project: str | None = None, unscoped: bool = False
    ) -> list[Session]:
        """Most recently updated first: a project's sessions, those outside any project
        (``unscoped``), or all of them."""
        ...

    def delete_session(self, session_id: str) -> None: ...

    def get_meta(self, key: str) -> str | None: ...

    def set_meta(self, key: str, value: str) -> None: ...

    def transaction(self) -> AbstractContextManager[None]: ...

    def revision(self) -> Hashable:
        """A token that changes whenever the stored contents may have changed, through this
        store or another process; equal tokens mean nothing was written in between. Callers
        cache derived views (the web UI's experience overview) against it."""
        ...

    def clone(self, path: str = ":memory:") -> GraphStore:
        """An independent copy of the whole store."""
        ...

    def close(self) -> None: ...
