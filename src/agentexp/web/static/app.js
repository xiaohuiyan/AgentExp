// AgentExp web UI. Everything from the model or the library is inserted as text, never HTML.
"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const state = {};

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") el.className = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === undefined || child === null || child === false) continue;
    el.append(child instanceof Node ? child : String(child));
  }
  return el;
}

async function api(path, body, method) {
  const response = await fetch(path, {
    method: method || (body === undefined ? "GET" : "POST"),
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : response.statusText);
  }
  return data;
}

let toastTimer;
function toast(message, error = false) {
  const el = $("#toast");
  el.textContent = message;
  el.className = "toast" + (error ? " error" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), error ? 6000 : 3000);
}

async function busy(button, work, note) {
  button.disabled = true;
  if (note) note.textContent = t(note.dataset.busy || "");
  try {
    return await work();
  } catch (err) {
    toast(`${t("error.generic")}: ${err.message}`, true);
    return null;
  } finally {
    button.disabled = false;
    if (note) note.textContent = "";
  }
}

// Minimal safe rendering: fenced code blocks and paragraphs.
function renderText(text) {
  const parts = String(text || "").split(/```[^\n]*\n?/);
  const out = document.createDocumentFragment();
  parts.forEach((part, i) => {
    if (!part.trim()) return;
    if (i % 2 === 1) out.append(h("pre", {}, part.replace(/\n$/, "")));
    else part.split(/\n{2,}/).forEach((p) => p.trim() && out.append(h("p", {}, p.trim())));
  });
  return out;
}

const badge = (text, cls = "") => h("span", { class: `badge ${cls || text}` }, text);
const fmt = (n, d = 2) => (n === null || n === undefined ? "–" : Number(n).toFixed(d));
const pct = (n) => (n === null || n === undefined ? "–" : `${Math.round(n * 100)}%`);
const tokens = (cost) => (cost ? (cost.input_tokens || 0) + (cost.output_tokens || 0) : 0);
const short = (text, n = 160) => (text.length > n ? text.slice(0, n) + "…" : text);
const list = (value) => (value || "").split(",").map((s) => s.trim()).filter(Boolean);

function unitLink(id) {
  return h("a", { class: "link mono", href: "#", onclick: (e) => { e.preventDefault(); openUnit(id); } }, id);
}

function contextFrom(prefix) {
  const permissions = list($(`#${prefix}-permissions`).value);
  return {
    executor: $(`#${prefix}-executor`).value.trim() || null,
    role: $(`#${prefix}-role`).value.trim() || null,
    task_family: $(`#${prefix}-family`).value.trim() || null,
    permissions: permissions.length ? permissions : null,
  };
}

function table(headers, rows) {
  return h("table", { class: "table" },
    h("thead", {}, h("tr", {}, headers.map((x) => h("th", {}, x)))),
    h("tbody", {}, rows));
}

// --- status ------------------------------------------------------------------------------

async function refreshStatus() {
  try {
    const s = await api("/api/status");
    state.status = s;
    const units = s.stats.units || {};
    const box = $("#status");
    box.replaceChildren(
      h("span", { class: "pill" }, "LLM ", h("b", {}, [s.llm.provider, s.llm.model].filter(Boolean).join(" · "))),
      h("span", { class: "pill" }, "embed ", h("b", {}, s.embedder)),
      h("span", { class: "pill", title: s.mechanism }, "mech ", h("b", {}, s.mechanism.replace("mech_", "").slice(0, 6))),
      h("span", { class: "pill" }, "admitted ", h("b", {}, units.admitted || 0),
        units.candidate ? ` · candidate ${units.candidate}` : ""),
    );
    $("#empty-banner").classList.toggle("hidden", (units.admitted || 0) > 0);
  } catch (err) {
    toast(err.message, true);
  }
}

// --- compare -----------------------------------------------------------------------------

async function runCompare() {
  const task = $("#cmp-task").value.trim();
  if (!task) return $("#cmp-task").focus();
  const note = $("#cmp-busy");
  note.dataset.busy = "compare.running";
  const data = await busy($("#cmp-run"), () => api("/api/compare", { task, ...contextFrom("cmp") }), note);
  if (!data) return;
  state.compare = { data, judgements: {}, learned: null };
  renderCompare();
  refreshStatus();
}

function renderCompare() {
  const c = state.compare;
  if (!c) return;
  $("#cmp-result").classList.remove("hidden");
  $("#cmp-learn").classList.remove("hidden");
  for (const side of ["left", "right"]) {
    const root = $(`#side-${side}`);
    const r = c.data[side];
    $("[data-meta]", root).textContent =
      `${fmt(r.seconds, 1)} ${t("meta.seconds")} · ${tokens(r.cost)} ${t("meta.tokens")}`;
    const output = $("[data-output]", root);
    output.replaceChildren(r.error ? h("p", { class: "error" }, r.error) : renderText(r.output));
    renderJudge(side, $("[data-judge]", root));
  }
  renderGuidance($("#side-right"), c.data.right);
  renderLearned();
}

function renderGuidance(root, right) {
  const g = right.guidance;
  const box = $("[data-guidance]", root);
  $("summary", box).textContent = g.items.length
    ? `${t("compare.guidanceTitle")} (${g.items.length})`
    : t("compare.noGuidance");
  const f = right.funnel;
  $("[data-funnel]", box).replaceChildren(
    h("span", { class: "step" }, `${t("compare.retrieved")} ${f.retrieved}`), "→",
    h("span", { class: "step" }, `${t("compare.selected")} ${f.selected}`), "→",
    h("span", { class: "step" }, `${t("compare.supplied")} ${f.supplied}`),
    right.consult_cost ? h("span", { class: "muted" }, `· ${fmt(right.consult_cost.seconds * 1000, 0)} ms`) : "",
  );
  $("[data-items]", box).replaceChildren(...g.items.map((item) => h("div", { class: "item" },
    h("div", {}, badge(item.form, "accent"), unitLink(item.unit_id)),
    h("div", { class: "text" }, item.text),
    h("div", { class: "sub" }, `${t("col.when")}: ${item.when} · ${t("col.reliability")} ${fmt(item.reliability)}`),
    item.open_checks.length ? h("div", { class: "sub" }, `⚑ ${item.open_checks.join("; ")}`) : "",
  )));
  $("[data-rendered]", box).textContent = g.rendered || "—";
  const excluded = f.excluded || [];
  $("[data-excluded]", box).replaceChildren(excluded.length ? h("details", {},
    h("summary", {}, `${t("compare.excluded")} (${excluded.length})`),
    excluded.map((x) => h("div", { class: "item" },
      h("div", {}, badge("excluded"), unitLink(x.unit_id)),
      h("div", { class: "sub" }, x.reason),
      h("div", { class: "text" }, short(x.text, 220))))) : "");
}

function renderJudge(side, root) {
  const verdict = state.compare.judgements[side];
  const feedback = h("input", { placeholder: t("compare.feedback") });
  const send = (body) => busy(root.querySelector("button"), async () => {
    const res = await api("/api/judge", { compare_id: state.compare.data.id, side, ...body });
    state.compare.judgements[side] = res;
    renderJudge(side, root);
  });
  root.replaceChildren(
    h("button", { class: "ok", onclick: () => send({ success: true, feedback: feedback.value }) }, t("compare.success")),
    h("button", { class: "no", onclick: () => send({ success: false, feedback: feedback.value }) }, t("compare.failure")),
    feedback,
    h("button", { class: "ghost", onclick: () => send({ auto: true, reference: $("#cmp-reference").value }) }, t("compare.auto")),
    verdict ? h("div", { class: "verdict" },
      badge(verdict.success ? "success" : "failure"),
      h("span", { class: "muted" }, `${t("compare.judgedBy")} ${verdict.source}`),
      verdict.feedback ? ` — ${verdict.feedback}` : "") : "",
  );
}

async function learn() {
  const c = state.compare;
  if (!Object.keys(c.judgements).length) return toast(t("compare.judgeFirst"), true);
  const data = await busy($("#cmp-learn-btn"), () => api("/api/learn", { compare_id: c.data.id }));
  if (!data) return;
  c.learned = data;
  renderLearned();
  refreshStatus();
}

function renderLearned() {
  const box = $("#cmp-learned");
  const data = state.compare && state.compare.learned;
  if (!data) return box.replaceChildren();
  $("#cmp-learn-btn").disabled = true;
  box.replaceChildren(renderFormation(data));
}

function renderFormation(data) {
  const parts = [];
  parts.push(h("h4", {}, t("compare.formed")));
  parts.push(data.formed.length ? data.formed.map((u) => h("div", { class: "item" },
    h("div", {}, badge(u.status), badge(u.form, "accent"), unitLink(u.id)),
    h("div", { class: "text" }, u.text),
    h("div", { class: "sub" }, `${t("col.when")}: ${u.when}`))) : h("p", { class: "muted" }, t("compare.nothingFormed")));
  if (data.rejected && data.rejected.length) {
    parts.push(h("h4", {}, t("formation.rejected")));
    parts.push(data.rejected.map((r) => h("div", { class: "item" },
      h("div", { class: "text" }, short(r.text, 200)), h("div", { class: "sub" }, r.reason))));
  }
  if (data.decisions && data.decisions.length) {
    parts.push(h("h4", {}, t("compare.decisions")));
    parts.push(decisionsTable(data.decisions));
  }
  return h("div", {}, parts);
}

function decisionsTable(decisions) {
  return table([t("col.operation"), t("col.unit"), t("col.check"), t("col.reason")],
    decisions.map((d) => h("tr", {},
      h("td", {}, badge(d.operation)), h("td", {}, unitLink(d.unit_id)),
      h("td", {}, d.check_level), h("td", {}, d.reason))));
}

// --- distilled experience ------------------------------------------------------------------

async function loadExperience() {
  const params = new URLSearchParams({ status: $("#xp-status").value, sort: $("#xp-sort").value });
  if ($("#xp-form").value) params.set("form", $("#xp-form").value);
  if ($("#xp-q").value.trim()) params.set("q", $("#xp-q").value.trim());
  try {
    state.experience = await api(`/api/experience?${params}`);
    renderExperience();
  } catch (err) {
    toast(err.message, true);
  }
}

function renderExperience() {
  const d = state.experience;
  if (!d) return;
  const o = d.overview;
  const stat = (label, value, extra) => h("div", { class: "stat" }, h("div", { class: "label" }, label),
    h("div", { class: "value" }, value), extra || "");
  const dist = (counts, prefix) => h("div", { class: "dist" },
    Object.entries(counts).map(([k, n]) => badge(`${t(`${prefix}.${k}`)} ${n}`, "accent")));
  $("#xp-overview").replaceChildren(
    stat(t("xp.total"), o.units, dist(o.by_form, "form")),
    stat(t("xp.sources"), o.trajectories, h("div", { class: "dist" }, badge(t("xp.families", { n: o.families })))),
    stat(t("xp.avgReliability"), fmt(o.reliability), o.reliability !== null
      ? h("div", { class: "bar" }, h("span", { style: `width:${Math.round(o.reliability * 100)}%` })) : ""),
    stat(t("xp.applied"), o.applied, dist(o.by_type, "type")),
  );
  const box = $("#xp-groups");
  if (!d.groups.length) return box.replaceChildren(h("div", { class: "card muted" }, t("xp.empty")));
  box.replaceChildren(...d.groups.map((g) => h("div", { class: "xp-group" },
    h("h3", {}, g.family || t("xp.noFamily"), badge(String(g.units.length))),
    h("div", { class: "xp-grid" }, g.units.map(experienceCard)))));
}

function experienceCard(u) {
  const g = u.guidance;
  let body;
  if (g.kind === "procedure") {
    body = [
      h("div", { class: "title" }, g.name),
      g.description ? h("div", { class: "body muted" }, g.description) : "",
      g.preconditions.length ? h("div", {}, h("div", { class: "label" }, t("xp.preconditions")),
        h("div", { class: "chips" }, g.preconditions.map((p) => h("span", { class: "chip" }, p)))) : "",
      g.steps.length ? h("div", {}, h("div", { class: "label" }, t("xp.steps")),
        h("ol", {}, g.steps.map((step) => h("li", {}, step)))) : "",
      g.termination ? h("div", { class: "sub muted" }, `${t("xp.termination")}: ${g.termination}`) : "",
      g.code ? h("pre", { class: "block" }, g.code) : "",
    ];
  } else if (g.kind === "precedent") {
    body = [h("div", { class: "body" }, g.summary),
      h("div", { class: "sub muted" }, `${t("xp.precedentOf")}: `, h("span", { class: "mono" }, g.trajectory_id))];
  } else {
    body = [h("div", { class: "body" }, g.text)];
  }
  const conditions = u.conditions.map((c) => h("span", { class: `chip${c.essential ? " essential" : ""}` },
    c.statement, c.key ? h("code", {}, c.key) : ""));
  const success = u.usage.applied ? ` · ${pct(u.usage.success / u.usage.applied)} ✓` : "";
  return h("article", { class: `xp-card ${u.form}` },
    h("div", { class: "head" },
      badge(t(`form.${u.form}`), "accent"),
      ...u.types.map((x) => badge(t(`type.${x}`), x === "failure" ? "bad" : x === "success" ? "good" : "")),
      u.granularity !== "task" ? badge(u.granularity) : "",
      u.status !== "admitted" ? badge(u.status) : "",
      ...u.flags.filter((f) => f.startsWith("review:")).slice(0, 2).map((f) => badge(f.replace("review:", "⚑ ").split(":")[0], "flag")),
      unitLink(u.id)),
    h("div", {}, body),
    h("div", {}, h("div", { class: "label" }, t("xp.when")), h("div", {}, u.when),
      conditions.length ? h("div", { class: "chips" }, conditions) : ""),
    h("div", { class: "metrics" },
      h("div", {}, h("div", { class: "label" }, t("xp.reliability")),
        h("span", { class: "v" }, fmt(u.reliability)), h("span", { class: "muted" }, ` · ${u.check_level}`),
        h("div", { class: "bar" }, h("span", { style: `width:${Math.round(u.reliability * 100)}%` }))),
      h("div", {}, h("div", { class: "label" }, t("xp.use")),
        h("span", { class: "v" }, `${u.usage.supplied} / ${u.usage.applied}`), h("span", { class: "muted" }, success)),
      h("div", {}, h("div", { class: "label" }, t("xp.gain")),
        h("span", { class: "v" }, u.gain === null ? "–" : `${u.gain >= 0 ? "+" : ""}${fmt(u.gain)}`),
        u.gain_stderr !== null && u.gain !== null ? h("span", { class: "muted" }, ` ± ${fmt(u.gain_stderr)}`) : "")),
    h("details", {},
      h("summary", {}, `${t("xp.distilledFrom")} ${u.sources.length} · ${t("xp.formedBy")} ${u.formed_by || u.origin}`,
        u.lineage.length ? ` · ${t("xp.merged", { n: u.lineage.length })}` : ""),
      u.sources.map((src) => h("div", { class: `source ${src.outcome || ""}` },
        h("div", {}, src.outcome ? badge(src.outcome) : "", src.role === "contradicts" ? badge("contradicts", "bad") : "",
          src.derived ? badge(t("xp.derived")) : "", src.task || src.trajectory_id),
        h("div", { class: "acts" }, src.steps.map((step) => h("div", { class: step.error ? "err" : "" },
          `${step.index}. ${short(step.action, 110)}`)))))),
  );
}

// --- library -----------------------------------------------------------------------------

async function loadLibrary() {
  const params = new URLSearchParams();
  for (const [key, id] of [["status", "lib-status"], ["form", "lib-form"], ["family", "lib-family"], ["q", "lib-q"]]) {
    const value = $(`#${id}`).value.trim();
    if (value) params.set(key, value);
  }
  try {
    state.library = await api(`/api/units?${params}`);
    renderLibrary();
  } catch (err) {
    toast(err.message, true);
  }
}

function renderLibrary() {
  const rows = state.library || [];
  const el = $("#lib-table");
  if (!rows.length) return el.replaceChildren(h("tr", {}, h("td", { class: "muted" }, t("library.empty"))));
  el.replaceChildren(
    h("thead", {}, h("tr", {}, [t("col.status"), t("col.form"), t("col.guidance"), t("col.when"),
      t("col.reliability"), t("col.family")].map((x) => h("th", {}, x)))),
    h("tbody", {}, rows.map((u) => h("tr", { class: "clickable", onclick: () => openUnit(u.id) },
      h("td", {}, badge(u.status)), h("td", {}, u.form),
      h("td", { class: "text" }, short(u.text), u.flags.length ? h("div", { class: "sub muted" }, u.flags.join(" · ")) : ""),
      h("td", { class: "muted" }, short(u.when, 90)),
      h("td", { class: "num" }, fmt(u.reliability)), h("td", {}, u.task_family || "–")))),
  );
}

async function openUnit(id) {
  let d;
  try {
    d = await api(`/api/units/${encodeURIComponent(id)}`);
  } catch (err) {
    return toast(err.message, true);
  }
  state.drawer = d;
  renderDrawer();
  $("#drawer").classList.remove("hidden");
}

function renderDrawer() {
  const d = state.drawer;
  if (!d) return;
  const u = d.unit;
  const s = d.summary;
  const kv = (pairs) => h("dl", { class: "kv" }, pairs.filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
  $("#drawer-body").replaceChildren(
    h("div", {}, badge(s.status), badge(s.form, "accent"), badge(u.origin), badge(`check: ${s.check_level}`),
      ...s.flags.map((f) => badge(f, "flag"))),
    h("h4", {}, t("drawer.guidance")), renderText(d.text),
    h("h4", {}, t("drawer.conditions")),
    h("p", {}, u.conditions.when),
    u.conditions.items.length ? table([t("col.condition"), "key", ""], u.conditions.items.map((c) => h("tr", {},
      h("td", {}, c.statement), h("td", { class: "mono" }, c.key || "–"), h("td", {}, c.essential ? badge("essential", "bad") : "")))) : "",
    h("h4", {}, t("drawer.usage")),
    kv([
      [t("col.reliability"), fmt(s.reliability)],
      ["utility", `${fmt(d.utility.mean)} (${d.utility.observations} obs)`],
      ["gain", d.gain.describe],
      ["retrieved / selected / supplied / applied",
        `${d.usage.retrieved} / ${d.usage.selected} / ${d.usage.supplied} / ${d.usage.applied}`],
    ]),
    h("h4", {}, t("drawer.meta")),
    kv([
      ["id", u.id], ["version", u.version], ["formed_by", u.formed_by], [t("col.family"), u.task_family],
      ["producers", (u.producers || []).join(", ")], ["mechanism", u.mechanism_id],
      ["lineage", (u.lineage || []).length ? h("span", {}, u.lineage.map((id) => [unitLink(id), " "])) : ""],
    ]),
    h("h4", {}, t("drawer.evidence")),
    d.evidence.length ? d.evidence.map(renderEvidence) : h("p", { class: "muted" }, t("common.none")),
    h("h4", {}, t("drawer.keys")),
    d.keys.map((k) => h("div", { class: "item" }, badge(k.kind, "accent"), short(k.text, 240))),
    h("h4", {}, t("drawer.relations")),
    d.relations.length ? table(["type", "", "check"], d.relations.map((r) => {
      const other = r.src === u.id ? r.dst : r.src;
      return h("tr", {}, h("td", {}, r.src === u.id ? `${r.type} →` : `← ${r.type}`),
        h("td", {}, other.startsWith("exp_") ? unitLink(other) : h("span", { class: "mono" }, other)), h("td", {}, r.check));
    })) : h("p", { class: "muted" }, t("common.none")),
    h("h4", {}, t("drawer.history")),
    table(["v", t("col.operation"), t("col.check"), t("col.reason"), "mechanism"], d.history.map((x) => h("tr", {},
      h("td", { class: "num" }, x.version), h("td", {}, badge(x.operation)), h("td", {}, x.check_level),
      h("td", {}, x.reason), h("td", { class: "mono muted" }, (x.mechanism_id || "").replace("mech_", "").slice(0, 6))))),
  );
}

function renderEvidence(e) {
  const [start, end] = e.step_span || [0, e.steps.length - 1];
  return h("div", { class: "item" },
    h("div", {}, badge(e.role, e.role === "supports" ? "good" : "bad"), e.outcome ? badge(e.outcome) : "",
      e.derived ? badge("derived") : "", h("span", { class: "muted" }, ` ${e.trajectory_id} · steps ${start}–${end}`)),
    h("div", { class: "text" }, e.task || ""),
    h("div", { class: "steps" }, e.steps.map((step, i) => h("div", { class: `step${i >= start && i <= end ? " cited" : ""}` },
      h("div", { class: "mono" }, `${i}. ${step.action}`),
      step.observation ? h("div", { class: "obs" }, short(step.observation, 300)) : ""))));
}

// --- formation and maintenance -------------------------------------------------------------

const EXAMPLE_TRAJECTORY = {
  task: "Make the failing tests of the inventory service pass",
  steps: [
    { action: "run: pytest", observation: "ModuleNotFoundError: No module named 'yaml'", error: "ModuleNotFoundError: No module named 'yaml'" },
    { action: "read: pyproject.toml", observation: "dependencies = [\"pyyaml>=6\", \"fastapi\"]" },
    { action: "run: pip install -e .", observation: "Successfully installed PyYAML-6.0.2" },
    { action: "run: pytest", observation: "31 passed in 1.12s" },
  ],
  outcome: "success",
  task_family: "python-test-repair",
};

async function formTrajectory() {
  const body = {
    format: $("#tr-format").value,
    content: $("#tr-content").value,
    outcome: $("#tr-outcome").value,
    task: $("#tr-task").value.trim() || null,
    task_family: $("#tr-family").value.trim() || null,
    feedback: $("#tr-feedback").value,
    maintain: $("#tr-maintain").checked,
  };
  const data = await busy($("#tr-run"), () => api("/api/trajectories", body));
  if (!data) return;
  state.formation = data;
  renderFormationResult();
  refreshStatus();
}

function renderFormationResult() {
  if (state.formation) $("#tr-result").replaceChildren(renderFormation(state.formation));
}

async function maintain(dryRun) {
  const button = dryRun ? $("#mt-preview") : $("#mt-apply");
  const data = await busy(button, () => api("/api/maintain", { dry_run: dryRun, sweep: $("#mt-sweep").checked }));
  if (!data) return;
  state.plan = data;
  renderPlan();
  if (!dryRun) refreshStatus();
}

function renderPlan() {
  const p = state.plan;
  if (!p) return;
  $("#mt-result").replaceChildren(
    h("p", {}, badge(p.applied ? t("maintain.applied_note") : t("maintain.preview_note"), p.applied ? "good" : "flag"),
      ...Object.entries(p.summary).map(([op, n]) => badge(`${op} ${n}`, op))),
    p.decisions.length ? decisionsTable(p.decisions) : h("p", { class: "muted" }, t("maintain.empty")),
    ...(p.notes || []).map((n) => h("p", { class: "muted" }, n)),
  );
}

// --- retrieval -------------------------------------------------------------------------------

async function runSearch() {
  const query = $("#rt-query").value.trim();
  if (!query) return $("#rt-query").focus();
  const data = await busy($("#rt-run"), () => api("/api/search", { query, ...contextFrom("rt") }));
  if (!data) return;
  state.search = data;
  renderSearch();
}

function renderSearch() {
  const d = state.search;
  if (!d) return;
  $("#rt-result").replaceChildren(
    h("div", { class: "card" }, h("h3", {}, t("retrieval.candidates")),
      d.candidates.length ? table(["#", t("col.outcome"), t("col.score"), t("col.source"), t("col.guidance"), t("col.reason")],
        d.candidates.map((c, i) => h("tr", { class: "clickable", onclick: () => openUnit(c.id) },
          h("td", { class: "num" }, i + 1), h("td", {}, badge(c.outcome.replace(" ", "-"), c.outcome === "selected" ? "selected" : c.outcome === "excluded" ? "excluded" : "")),
          h("td", { class: "num" }, fmt(c.score, 4)), h("td", {}, c.source),
          h("td", { class: "text" }, short(c.text), h("div", { class: "sub muted" }, short(c.when, 100))),
          h("td", { class: "muted" }, c.why || "")))) : h("p", { class: "muted" }, t("retrieval.none"))),
    h("div", { class: "card" }, h("h3", {}, t("retrieval.decision")),
      h("p", {}, badge(d.decision, d.decision === "use" ? "good" : "flag"), d.reason || "", d.explored ? badge("explored") : ""),
      h("h3", {}, t("retrieval.final")), h("pre", { class: "block" }, d.guidance.rendered || "—")),
  );
}

// --- batch evaluation ------------------------------------------------------------------------

async function runEval() {
  const tasks = $("#ev-tasks").value.split("\n").map((line) => line.trim()).filter(Boolean).map((line) => {
    const [task, reference = ""] = line.split("||").map((s) => s.trim());
    return { task, reference };
  });
  if (!tasks.length) return $("#ev-tasks").focus();
  const repeats = Number($("#ev-repeats").value) || 1;
  toast(t("eval.running"));
  const data = await busy($("#ev-run"), () => api("/api/eval", { tasks, repeats }));
  if (!data) return;
  state.eval = data;
  renderEval();
  refreshStatus();
}

function renderEval() {
  const d = state.eval;
  if (!d) return;
  const s = d.success;
  const stat = (label, value, bar) => h("div", { class: "stat" }, h("div", { class: "label" }, label),
    h("div", { class: "value" }, value), bar !== undefined ? h("div", { class: "bar" }, h("span", { style: `width:${Math.round(bar * 100)}%` })) : "");
  const tr = d.transitions;
  const group = (key, label) => h("div", { class: "stat" }, h("div", { class: "label" }, `${label} (${tr[key].length})`),
    h("ul", {}, tr[key].map((x) => h("li", {}, short(x, 90)))));
  $("#ev-result").replaceChildren(
    h("div", { class: "stats" },
      stat(t("eval.with"), pct(s.a), s.a), stat(t("eval.without"), pct(s.b), s.b),
      stat(t("eval.diff"), `${s.difference >= 0 ? "+" : ""}${fmt(s.difference)}${s.stderr !== null ? ` ± ${fmt(s.stderr)}` : ""}`),
      stat(t("eval.n"), s.n)),
    h("div", { class: "card", style: "margin-top:14px" }, h("div", { class: "transitions" },
      group("only_with", t("eval.onlyWith")), group("only_without", t("eval.onlyWithout")),
      group("both", t("eval.both")), group("neither", t("eval.neither")))),
    h("div", { class: "card" }, h("h3", {}, t("eval.cost")),
      table(["", "LLM calls", t("meta.tokens"), t("meta.seconds")], [
        ["with", d.cost_with], ["without", d.cost_without],
      ].map(([name, c]) => h("tr", {}, h("td", {}, name === "with" ? t("compare.with") : t("compare.without")),
        h("td", { class: "num" }, c.llm_calls), h("td", { class: "num" }, tokens(c)), h("td", { class: "num" }, fmt(c.seconds, 1)))))),
    h("div", { class: "card" }, h("h3", {}, t("eval.runs")),
      table([t("col.task"), "", t("col.success")], d.runs.map((r) => h("tr", {},
        h("td", {}, short(r.task, 120)), h("td", {}, r.condition === "with" ? t("compare.with") : t("compare.without")),
        h("td", {}, badge(r.success ? "success" : "failure")))))),
  );
}

// --- wiring ----------------------------------------------------------------------------------

function showTab(name) {
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((s) => s.classList.toggle("hidden", s.id !== `tab-${name}`));
  if (name === "library") loadLibrary();
  if (name === "experience") loadExperience();
  location.hash = name;
}

function rerender() {
  applyI18n();
  $("#lang").textContent = LANG === "zh" ? "EN" : "中文";
  renderCompare();
  renderLibrary();
  renderExperience();
  renderDrawer();
  renderFormationResult();
  renderPlan();
  renderSearch();
  renderEval();
}

function init() {
  document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  $("#lang").addEventListener("click", () => { setLang(LANG === "zh" ? "en" : "zh"); rerender(); });
  $("#seed").addEventListener("click", async () => {
    const data = await busy($("#seed"), () => api("/api/seed", {}));
    if (data) { toast(t("seed.done", { formed: data.formed })); refreshStatus(); loadLibrary(); loadExperience(); }
  });
  $("#cmp-run").addEventListener("click", runCompare);
  $("#cmp-task").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) runCompare(); });
  $("#cmp-learn-btn").addEventListener("click", learn);
  for (const id of ["lib-status", "lib-form"]) $(`#${id}`).addEventListener("change", loadLibrary);
  for (const id of ["lib-family", "lib-q"]) $(`#${id}`).addEventListener("keydown", (e) => e.key === "Enter" && loadLibrary());
  $("#lib-refresh").addEventListener("click", loadLibrary);
  for (const id of ["xp-status", "xp-form", "xp-sort"]) $(`#${id}`).addEventListener("change", loadExperience);
  $("#xp-q").addEventListener("keydown", (e) => e.key === "Enter" && loadExperience());
  $("#xp-refresh").addEventListener("click", loadExperience);
  $("#drawer-close").addEventListener("click", () => $("#drawer").classList.add("hidden"));
  document.addEventListener("keydown", (e) => e.key === "Escape" && $("#drawer").classList.add("hidden"));
  $("#tr-example").addEventListener("click", () => {
    $("#tr-format").value = "trajectory";
    $("#tr-content").value = JSON.stringify(EXAMPLE_TRAJECTORY, null, 2);
  });
  $("#tr-run").addEventListener("click", formTrajectory);
  $("#mt-preview").addEventListener("click", () => maintain(true));
  $("#mt-apply").addEventListener("click", () => maintain(false));
  $("#rt-run").addEventListener("click", runSearch);
  $("#ev-run").addEventListener("click", runEval);
  rerender();
  refreshStatus();
  const start = location.hash.slice(1);
  showTab(["compare", "experience", "library", "formation", "retrieval", "eval"].includes(start) ? start : "compare");
}

init();
