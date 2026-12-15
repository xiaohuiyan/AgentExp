"""What the web UI is currently serving: the open libraries, the model, its answer agent,
and per-library MCP tools. Built from :mod:`agentexp.settings` and replaced as a whole when
settings change."""

from __future__ import annotations

from agentexp.agent import AnswerAgent
from agentexp.integrations.mcp_server import ExperienceTools
from agentexp.library import ExperienceLibrary
from agentexp.llm.base import LLM
from agentexp.multi import LibraryConfig, LibraryManager, LibraryOpener
from agentexp.search import WebSearch
from agentexp.settings import Settings, library_label


class Runtime:
    """What the app is currently serving. Replaced as a whole when settings change."""

    def __init__(
        self,
        library: ExperienceLibrary,
        llm: LLM,
        provider: str | None,
        settings: Settings,
        search: WebSearch | None = None,
        manager: LibraryManager | None = None,
        opener: LibraryOpener | None = None,
    ) -> None:
        self.llm = llm
        self.provider = provider
        self.settings = settings
        self.search = search
        self.agent = AnswerAgent(llm)
        if manager is None:
            configs = list(settings.libraries)
            if not configs:
                configs = [
                    LibraryConfig(
                        id="default",
                        name=library_label(settings.db),
                        path=settings.db or ":memory:",
                    )
                ]
            default_id = (
                settings.default_library
                if any(c.id == settings.default_library for c in configs)
                else configs[0].id
            )
            manager = LibraryManager(
                configs,
                default_id=default_id,
                opened={default_id: library},
                opener=opener,
            )
        self.manager = manager
        if settings.library_dir.strip():
            discovered = self.manager.discover_from_directory(settings.library_dir)
            if discovered:
                self.settings = self.settings.model_copy(
                    update={"libraries": self.manager.list_configs()}
                )
        self._tools_cache: dict[int, ExperienceTools] = {}

    @property
    def library(self) -> ExperienceLibrary:
        return self.manager.get_default()

    @property
    def tools(self) -> ExperienceTools:
        return self.tools_for(None)

    def get_library(self, library_id: str | None = None) -> ExperienceLibrary:
        return self.manager.get(library_id)

    def tools_for(self, library_id: str | None = None) -> ExperienceTools:
        lib = self.get_library(library_id)
        key = id(lib)
        cached = self._tools_cache.get(key)
        if cached is None:
            cached = ExperienceTools(lib, auto_maintain=False)
            self._tools_cache[key] = cached
        return cached

    def sync_settings_libraries(self) -> Settings:
        """Sync ``settings.libraries``, ``default_library``, and ``db`` from ``manager``."""
        self.settings = self.settings.model_copy(
            update={
                "libraries": self.manager.list_configs(),
                "default_library": self.manager.default_id,
                "db": self.manager.default_config.path,
            }
        ).opened()
        return self.settings
