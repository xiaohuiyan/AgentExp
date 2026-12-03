"""Settings of the web UI: which model answers, judges, and forms experience, which embedder
indexes it, which web search (if any) adds a third answer, and which library file is open.

They live in ``settings.yaml`` in the working directory (or the file named by ``--config`` or
``AGENTEXP_SETTINGS``). The web UI reads that file at start-up, and saving on the Settings page
rewrites it, so the next ``agentexp ui`` opens the same library with the same model. Settings
are saved without secrets. API keys entered on the page are kept in this process's environment
only: they are never written to disk and never sent back to the browser."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from agentexp.integrations.mcp_server import ExperienceTools
from agentexp.library import ExperienceLibrary
from agentexp.llm.base import LEXICAL, LLM, embedder_name
from agentexp.llm.deepseek import DEEPSEEK_BASE_URL, DEFAULT_DEEPSEEK_MODEL
from agentexp.llm.glm import DEFAULT_GLM_MODEL, GLM_CODING_BASE_URL
from agentexp.search import SearchError, WebSearch, search_from_spec
from agentexp.web.agent import AnswerAgent

CONFIG_ENV = "AGENTEXP_SETTINGS"
CONFIG_FILE = "settings.yaml"  # in the working directory, unless a path is given
LEGACY_CONFIG = Path.home() / ".agentexp" / "ui.json"  # read once if no settings.yaml exists
_HEADER = """\
# AgentExp settings, read by `agentexp ui` and the web UI's Settings page.
# Saving on the page rewrites this file. API keys are never stored here: set them in the
# environment (for example ZHIPUAI_API_KEY) or enter them on the page for this run only.
"""
MAX_RECENT = 6

# Provider -> the environment variable its API key is read from (None: no key needed).
LLM_KEYS: dict[str, str | None] = {
    "deepseek": "DEEPSEEK_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "glm": "ZHIPUAI_API_KEY",
    "openai": "OPENAI_API_KEY",
}
EMBEDDER_KEYS: dict[str, str | None] = {
    "bm25": None,
    "aliyun": "DASHSCOPE_API_KEY",
    "zhipu": "ZHIPUAI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "st": None,
}
SEARCH_KEYS: dict[str, str | None] = {
    "": None,  # no web search: two answers, without and with experience
    "tavily": "TAVILY_API_KEY",
}
MAX_SEARCH_RESULTS = 10
# Provider -> the model and base URL the Settings page fills in for it. Left empty, a field
# still means the provider's own default.
LLM_DEFAULTS: dict[str, dict[str, str]] = {
    "glm": {"model": DEFAULT_GLM_MODEL, "base_url": GLM_CODING_BASE_URL},
    "deepseek": {"model": DEFAULT_DEEPSEEK_MODEL, "base_url": DEEPSEEK_BASE_URL},
}
_ALTERNATIVE_KEYS = {
    "ZHIPUAI_API_KEY": ("GLM_API_KEY", "ZAI_API_KEY"),
    "DASHSCOPE_API_KEY": ("ALIYUN_API_KEY",),
}


class SettingsError(ValueError):
    """Settings that cannot be applied; ``code`` tells the page what to offer."""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.code = code


class UISettings(BaseModel):
    db: str = "agentexp.db"
    llm_provider: str = "glm"  # GLM-5.4 on the Zhipu (BigModel) Coding Plan endpoint
    llm_model: str = ""
    """Not given: the provider's model from ``LLM_DEFAULTS`` (GLM-5.4 for ``glm``)."""
    llm_base_url: str = ""
    """Not given: the provider's base URL from ``LLM_DEFAULTS`` (the Coding Plan endpoint)."""
    embedder_provider: str = LEXICAL
    """``bm25``: no embedder, lexical search only. Settings saved before ``hash`` was removed
    are read as ``bm25``."""
    embedder_model: str = ""
    embedder_base_url: str = ""
    judge_support: bool = False
    """Admission asks the model whether the cited segments support each candidate."""
    judge_selection: bool = False
    """The model decides which retrieved experience fits a request, and restates it."""
    search_provider: str = ""
    """Empty: no web search. ``tavily``: each comparison adds an answer with experience and
    web search results."""
    search_max_results: int = Field(default=5, ge=1, le=MAX_SEARCH_RESULTS)
    recent: list[str] = Field(default_factory=list)
    """Library files opened before, most recent first."""

    @field_validator("search_provider", mode="before")
    @classmethod
    def _no_search(cls, value: str | None) -> str:
        return "" if not value or str(value).strip().lower() == "none" else str(value).strip()

    @field_validator("embedder_provider", mode="before")
    @classmethod
    def _without_hash(cls, value: str) -> str:
        return LEXICAL if not value or value == "hash" else value

    @model_validator(mode="after")
    def _provider_defaults(self) -> UISettings:
        defaults = LLM_DEFAULTS.get(self.llm_provider, {})
        if "llm_model" not in self.model_fields_set:
            self.llm_model = defaults.get("model", "")
        if "llm_base_url" not in self.model_fields_set:
            self.llm_base_url = defaults.get("base_url", "")
        return self

    @property
    def llm_spec(self) -> str:
        return _spec(self.llm_provider, self.llm_model, self.llm_base_url)

    @property
    def embedder_spec(self) -> str:
        return _spec(self.embedder_provider, self.embedder_model, self.embedder_base_url)

    @classmethod
    def from_specs(cls, db: str, llm: str, embedder: str = LEXICAL, **kw: Any) -> UISettings:
        lp, lm, lu = _parse(llm)
        ep, em, eu = _parse(embedder)
        return cls(
            db=db,
            llm_provider=lp,
            llm_model=lm,
            llm_base_url=lu,
            embedder_provider=ep,
            embedder_model=em,
            embedder_base_url=eu,
            **kw,
        )

    @classmethod
    def describe(cls, library: ExperienceLibrary, llm: LLM, provider: str | None) -> UISettings:
        """Best-effort settings for a library and model made elsewhere (embedding the app)."""
        model = getattr(llm, "model", None)
        policy = getattr(library, "policy", None)
        return cls(
            db=str(getattr(library.store, "path", "") or ""),
            llm_provider=provider or getattr(llm, "name", "") or "",
            llm_model=model if isinstance(model, str) else "",
            embedder_provider=embedder_name(library.embedder).split(":", 1)[0],
            judge_support=bool(getattr(policy, "judge_support", False)),
            judge_selection=library.selector_options.get("judge") is not None,
        )

    def opened(self) -> UISettings:
        """The same settings with ``db`` first among the recent libraries."""
        recent = [self.db, *(r for r in self.recent if r != self.db)][:MAX_RECENT]
        return self.model_copy(update={"recent": recent})


def _spec(provider: str, model: str, base_url: str) -> str:
    spec = provider.strip()
    if model.strip():
        spec += f":{model.strip()}"
    if base_url.strip():
        spec += f"{'' if model.strip() else ':'}@{base_url.strip()}"
    return spec


def _parse(spec: str) -> tuple[str, str, str]:
    provider, _, rest = spec.partition(":")
    model, _, base_url = rest.partition("@")
    return provider, model, base_url


# --- persistence --------------------------------------------------------------------------


def config_path(path: str | Path | None = None) -> Path:
    """The settings file: ``path``, else ``AGENTEXP_SETTINGS``, else ``settings.yaml`` here."""
    if path:
        return Path(path)
    env = os.environ.get(CONFIG_ENV) or os.environ.get("AGENTEXP_UI_CONFIG")
    return Path(env) if env else Path.cwd() / CONFIG_FILE


def to_document(settings: UISettings) -> dict[str, Any]:
    """The YAML layout: the library file, then the model and embedder each with its fields."""
    return {
        "db": settings.db,
        "llm": {
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "base_url": settings.llm_base_url,
        },
        "embedder": {
            "provider": settings.embedder_provider,
            "model": settings.embedder_model,
            "base_url": settings.embedder_base_url,
        },
        "judge_support": settings.judge_support,
        "judge_selection": settings.judge_selection,
        "search": {
            "provider": settings.search_provider,
            "max_results": settings.search_max_results,
        },
        "recent": list(settings.recent),
    }


def from_document(doc: Any) -> UISettings:
    """Settings from a YAML document. Fields left out keep their defaults; a document that
    does not fit the layout raises ``ValueError``."""
    if not isinstance(doc, dict):
        raise ValueError("settings.yaml must hold a mapping of settings")
    llm = doc.get("llm") or {}
    embedder = doc.get("embedder") or {}
    search = doc.get("search") or {}
    if not all(isinstance(part, dict) for part in (llm, embedder, search)):
        raise ValueError("llm, embedder, and search must be mappings")
    pairs = {
        "db": doc.get("db"),
        "llm_provider": llm.get("provider"),
        "llm_model": llm.get("model"),
        "llm_base_url": llm.get("base_url"),
        "embedder_provider": embedder.get("provider"),
        "embedder_model": embedder.get("model"),
        "embedder_base_url": embedder.get("base_url"),
        "judge_support": doc.get("judge_support"),
        "judge_selection": doc.get("judge_selection"),
        "search_provider": search.get("provider"),
        "search_max_results": search.get("max_results"),
        "recent": doc.get("recent"),
    }
    return UISettings.model_validate({k: v for k, v in pairs.items() if v is not None})


def load_settings(path: str | Path | None = None) -> UISettings | None:
    """The saved settings, or None when there are none or the file cannot be read. With no
    explicit path and no ``settings.yaml`` yet, a ``ui.json`` saved by an earlier version is
    read once; the next save writes ``settings.yaml``."""
    file = config_path(path)
    legacy = path is None and not os.environ.get(CONFIG_ENV) and not file.exists()
    try:
        if legacy and LEGACY_CONFIG.exists():
            return UISettings.model_validate(
                json.loads(LEGACY_CONFIG.read_text(encoding="utf-8"))
            )
        return from_document(yaml.safe_load(file.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, yaml.YAMLError):
        return None  # an unreadable file must not stop the UI from starting


def save_settings(settings: UISettings, path: str | Path | None = None) -> Path:
    """Write the settings as YAML, without secrets, replacing the file in one step."""
    file = config_path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    text = _HEADER + yaml.safe_dump(
        to_document(settings), sort_keys=False, allow_unicode=True, default_flow_style=False
    )
    tmp = file.with_name(file.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(file)
    return file


# --- keys ---------------------------------------------------------------------------------


def key_status() -> dict[str, bool]:
    """Which API key variables are set in this process; never their values."""
    names = {k for k in (*LLM_KEYS.values(), *EMBEDDER_KEYS.values(), *SEARCH_KEYS.values()) if k}
    return {
        name: any(os.environ.get(n) for n in (name, *_ALTERNATIVE_KEYS.get(name, ())))
        for name in sorted(names)
    }


def apply_keys(keys: dict[str, str]) -> None:
    """Set entered API keys for this process only. Unknown variable names are refused, so
    the page cannot set arbitrary environment variables."""
    allowed = set(key_status())
    for name, value in keys.items():
        if name not in allowed:
            raise SettingsError(f"not an API key variable: {name}")
        if value.strip():
            os.environ[name] = value.strip()


@contextmanager
def temporary_keys(keys: dict[str, str]) -> Iterator[None]:
    """Temporarily set entered API keys for a connection test, restoring the environment after."""
    allowed = set(key_status())
    previous: dict[str, str | None] = {}
    for name, value in keys.items():
        if name not in allowed:
            raise SettingsError(f"not an API key variable: {name}")
        if value.strip():
            previous[name] = os.environ.get(name)
    try:
        for name, value in keys.items():
            if value.strip():
                os.environ[name] = value.strip()
        yield
    finally:
        for name, old in previous.items():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


# --- building -----------------------------------------------------------------------------

Factory = Callable[[UISettings, bool], tuple[ExperienceLibrary, LLM]]
"""Builds the library and model for settings; the flag allows re-embedding the index."""


def missing_key(providers: dict[str, str | None], provider: str, base_url: str = "") -> str | None:
    """The key variable a provider needs and this process lacks. An OpenAI-compatible
    service at its own base URL may need no key (a local server), so it is not required."""
    name = providers.get(provider)
    if not name or (provider == "openai" and base_url.strip()):
        return None
    return None if key_status().get(name) else name


def build_llm(settings: UISettings) -> LLM:
    from agentexp.llm.specs import llm_from_spec

    missing = missing_key(LLM_KEYS, settings.llm_provider, settings.llm_base_url)
    if missing:
        raise SettingsError(f"model: {missing} is not set; enter the API key", "llm_key")
    try:
        llm = llm_from_spec(settings.llm_spec)
    except Exception as exc:  # unknown provider, missing key, missing SDK
        raise SettingsError(f"model: {exc}", "llm") from exc
    if llm is None:
        raise SettingsError("choose a model provider", "llm")
    return llm


def build_search(settings: UISettings) -> WebSearch | None:
    """The web search the settings name, or None when it is off."""
    if not settings.search_provider:
        return None
    if settings.search_provider not in SEARCH_KEYS:
        raise SettingsError(f"search: unknown provider {settings.search_provider}", "search")
    missing = missing_key(SEARCH_KEYS, settings.search_provider)
    if missing:
        raise SettingsError(f"search: {missing} is not set; enter the API key", "search_key")
    try:
        return search_from_spec(settings.search_provider)
    except SearchError as exc:
        raise SettingsError(f"search: {exc}", "search") from exc


def default_factory(settings: UISettings, reindex: bool = False) -> tuple[ExperienceLibrary, LLM]:
    from agentexp.llm.specs import embedder_from_spec
    from agentexp.maintenance import MaintenancePolicy
    from agentexp.store.sqlite import SQLiteGraphStore
    from agentexp.utilization import Judge

    db = settings.db.strip()
    if not db:
        raise SettingsError("enter a library file", "db")
    if db != ":memory:":
        parent = Path(db).expanduser().resolve().parent
        if not parent.is_dir():
            raise SettingsError(f"folder does not exist: {parent}", "db")
    llm = build_llm(settings)
    missing = missing_key(
        EMBEDDER_KEYS, settings.embedder_provider, settings.embedder_base_url
    )
    if missing:
        raise SettingsError(f"embedder: {missing} is not set; enter the API key", "embedder_key")
    try:
        embedder = embedder_from_spec(settings.embedder_spec)
    except Exception as exc:
        raise SettingsError(f"embedder: {exc}", "embedder") from exc
    store = None
    try:
        store = SQLiteGraphStore(str(Path(db).expanduser()) if db != ":memory:" else db)
        library = ExperienceLibrary(
            store,
            llm=llm,
            embedder=embedder,
            policy=MaintenancePolicy(judge_support=settings.judge_support),
            selector_options=(
                {"judge": Judge(llm, limit=3), "max_units": 8} if settings.judge_selection else {}
            ),
            reindex=reindex,
        )
    except Exception as exc:  # sqlite errors: not a database, permission denied
        if store is not None:
            store.close()  # the app keeps serving the library it had
        if isinstance(exc, ValueError) and "reindex=True" in str(exc):
            raise SettingsError(str(exc), "embedder_mismatch") from exc
        raise SettingsError(f"library: {exc}", "db") from exc
    return library, llm


class Runtime:
    """What the app is currently serving. Replaced as a whole when settings change."""

    def __init__(
        self,
        library: ExperienceLibrary,
        llm: LLM,
        provider: str | None,
        settings: UISettings,
        search: WebSearch | None = None,
    ) -> None:
        self.library = library
        self.llm = llm
        self.provider = provider
        self.settings = settings
        self.search = search
        self.agent = AnswerAgent(llm)
        self.tools = ExperienceTools(library, auto_maintain=False)
