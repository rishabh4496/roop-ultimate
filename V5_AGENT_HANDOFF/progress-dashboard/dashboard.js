const SNAPSHOT_URL = "/status.json";
const REFRESH_MS = 5000;
const CHILD_CAPACITY = 8;
const byId = (id) => document.getElementById(id);

function number(value, fallback = 0) {
  return Number.isInteger(value) && value >= 0 ? value : fallback;
}

function node(tag, className, text) {
  const result = document.createElement(tag);
  if (className) result.className = className;
  if (text !== undefined) result.textContent = String(text);
  return result;
}

function setText(id, value) {
  const target = byId(id);
  if (target) target.textContent = value;
}

function formatTime(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "Time not recorded";
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "medium",
    timeZone: "UTC",
  }).format(date) + " UTC";
}

function snapshotAgeSeconds(iso) {
  const stamp = Date.parse(iso);
  return Number.isFinite(stamp) ? Math.max(0, (Date.now() - stamp) / 1000) : Infinity;
}

function setPill(id, text, tone) {
  const target = byId(id);
  if (!target) return;
  target.textContent = text;
  target.className = `pill pill-${tone}`;
}

function renderPillars(pillars, total, verified) {
  const host = byId("pillar-grid");
  host.replaceChildren();
  for (const pillar of pillars) {
    const bound = Math.min(number(pillar.bound), number(pillar.total));
    const checked = Math.min(number(pillar.fully_verified), bound);
    const percent = pillar.total ? Math.round((checked / pillar.total) * 100) : 0;
    const card = node("article", "pillar-card");
    const head = node("div", "pillar-card-head");
    const title = node("div", "pillar-title");
    title.append(node("span", "pillar-id", pillar.id), node("h3", "", pillar.name));
    const score = node("strong", "pillar-score", `${checked}/${number(pillar.total)} verified`);
    head.append(title, score);
    const meter = node("div", "pillar-meter");
    meter.setAttribute("role", "progressbar");
    meter.setAttribute("aria-label", `${pillar.id} ${pillar.name}: fully verified stages`);
    meter.setAttribute("aria-valuemin", "0");
    meter.setAttribute("aria-valuemax", String(number(pillar.total)));
    meter.setAttribute("aria-valuenow", String(checked));
    const fill = node("span", "");
    fill.style.width = `${percent}%`;
    meter.append(fill);
    const meta = node("p", "pillar-meta", `${bound} of ${number(pillar.total)} stage receipts bound`);
    card.append(head, meter, meta);
    host.append(card);
  }
  setText("pillar-summary", `${verified} of ${total} stages fully verified`);
}

function stateClass(status) {
  if (status === "active") return "active";
  if (status === "completed") return "completed";
  if (status === "blocked") return "blocked";
  return "unknown";
}

function renderAgentSnapshot(snapshot, age) {
  const stations = byId("worker-stations");
  const roster = byId("agent-roster");
  stations.replaceChildren();
  roster.replaceChildren();

  const ttl = number(snapshot?.stale_after_seconds, 90);
  const usable = snapshot?.mode === "manual_tool_snapshot"
    && snapshot?.not_live === true
    && number(snapshot?.max_active_child_agents) === CHILD_CAPACITY
    && age <= ttl
    && Array.isArray(snapshot?.children);

  if (!usable) {
    byId("office-scene").setAttribute("aria-label", "No current agent tool snapshot is available. Worker positions and activity are not observable.");
    setText("agent-observability", "NOT OBSERVABLE");
    setText("agent-note", `No live agent feed is connected. The manual snapshot has expired; current child activity is not observable. Capacity is ${CHILD_CAPACITY} active child agents, with unused slots unassigned.`);
    stations.append(node("div", "scene-empty", "TOOL SNAPSHOT EXPIRED · ACTIVITY NOT OBSERVABLE"));
    roster.append(node("p", "empty-roster", "No current agent activity is displayed."));
    setPill("orchestrator-state", "NOT OBSERVABLE", "amber");
    return;
  }

  const children = snapshot.children.filter((agent) => agent.status === "active");
  const active = children.length;
  const unassigned = Math.max(0, CHILD_CAPACITY - active);
  setText("agent-observability", `${active}/${CHILD_CAPACITY} child slots active · ${unassigned} unassigned`);
  setText("agent-note", `Manual snapshot from Codex tool output · ${formatTime(snapshot.observed_utc)} · not live. Only tool-confirmed active children are shown. Completed or unused slots are not drawn as workers; unused capacity is unassigned. Snapshot expires after ${ttl} seconds.`);
  byId("office-scene").setAttribute("aria-label", `Manual tool snapshot: ${active} directly observed active child agents of ${CHILD_CAPACITY} maximum, ${unassigned} slots unassigned. Captured ${formatTime(snapshot.observed_utc)}. Not live.`);
  const orchestratorStatus = snapshot.orchestrator?.status === "active" ? "ACTIVE AT CAPTURE" : "NOT OBSERVED";
  setPill("orchestrator-state", orchestratorStatus, snapshot.orchestrator?.status === "active" ? "cyan" : "amber");

  for (const [index, agent] of children.entries()) {
    const status = stateClass(agent.status);
    const displayName = agent.name || agent.id || "Observed child agent";
    const initials = String(displayName).split(/[\s/_-]+/).filter(Boolean).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
    const station = node("article", `worker-station ${status}`);
    station.style.setProperty("--station-index", String(index));
    station.setAttribute("aria-label", `${displayName}, active at snapshot capture`);
    const avatar = node("span", "worker-avatar", initials || "?");
    avatar.setAttribute("aria-hidden", "true");
    const desk = node("span", "worker-desk", "");
    desk.setAttribute("aria-hidden", "true");
    const screen = node("span", "worker-screen", "ACTIVE");
    screen.setAttribute("aria-hidden", "true");
    station.append(avatar, screen, desk, node("strong", "worker-name", displayName), node("span", "worker-role", "ACTIVE CHILD"));
    stations.append(station);

    const card = node("article", "agent-card active");
    const top = node("div", "agent-card-top");
    top.append(node("strong", "agent-name", agent.id || displayName), node("span", "status-badge", "ACTIVE AT CAPTURE"));
    card.append(top, node("p", "agent-task", agent.task || "Current task details were not included in the snapshot."));
    roster.append(card);
  }

  const capacityNote = node("div", "capacity-note");
  capacityNote.setAttribute("role", "status");
  capacityNote.textContent = `${unassigned} unassigned child slots · no idle workers assumed`;
  stations.append(capacityNote);
}

function renderEvidence(items) {
  const host = byId("evidence-list");
  host.replaceChildren();
  for (const item of items) {
    const card = node("article", `evidence-card evidence-${item.state || "info"}`);
    const heading = node("div", "evidence-heading");
    heading.append(node("h3", "", item.label || "Evidence"), node("span", "evidence-state", (item.state || "info").toUpperCase()));
    card.append(heading, node("strong", "evidence-result", item.result || "Result not recorded."), node("p", "evidence-detail", item.detail || ""));
    if (item.artifact) card.append(node("code", "evidence-artifact", item.artifact));
    if (item.sha256) card.append(node("code", "evidence-hash", `SHA-256 ${item.sha256}`));
    host.append(card);
  }
}

function render(data) {
  const total = number(data?.ledger?.total_stages);
  const verified = Math.min(number(data?.ledger?.fully_verified_stages), total);
  const bound = Math.min(number(data?.ledger?.bound_stages), total);
  const age = snapshotAgeSeconds(data?.updated_utc);
  const stale = age > 90;

  setText("snapshot-time", formatTime(data?.updated_utc));
  setText("system-state", stale ? "MANUAL SNAPSHOT · STALE" : "MANUAL SNAPSHOT · CURRENT");
  setText("manager-task", `${verified}/${total} fully verified · ${bound}/${total} bound. Only unqualified passing evidence counts toward completion.`);
  setText("worktree-branch", `${data?.worktree?.branch || "Branch unknown"} · HEAD ${(data?.worktree?.head || "unknown").slice(0, 12)} · ${number(data?.worktree?.dirty_paths)} dirty paths`);
  setText("verified-count", String(verified));
  setText("stage-total", String(total));
  setText("bound-count", `${bound} / ${total}`);
  setText("receipt-note", `${number(data?.ledger?.receipt_status_counts?.PASS_WITH_LIMITS)} PASS_WITH_LIMITS · ${number(data?.ledger?.receipt_status_counts?.PASS_CORE_WITH_OPTIONAL_BLOCKERS)} PASS_CORE_WITH_OPTIONAL_BLOCKERS · ${number(data?.ledger?.receipt_status_counts?.PASS)} unqualified PASS`);

  const progress = byId("stage-progress");
  progress.setAttribute("aria-valuemax", String(total));
  progress.setAttribute("aria-valuenow", String(verified));
  byId("progress-fill").style.width = total ? `${(verified / total) * 100}%` : "0%";
  setPill("completion-state", verified === total && total > 0 ? "ALL VERIFIED" : "EVIDENCE LIMITED", verified === total && total > 0 ? "green" : "amber");

  const validation = data?.ledger?.validation || {};
  setPill("ledger-status", validation.valid === true && number(validation.errors) === 0 ? "VALID · WARNINGS" : "INVALID / UNKNOWN", validation.valid === true && number(validation.errors) === 0 ? "green" : "red");
  setText("error-count", String(number(validation.errors)));
  setText("warning-count", `${number(validation.warnings)} warnings`);
  setText("next-stage", validation.next_stage ? `Next stage: ${validation.next_stage}` : "Validator next stage: none reported");
  setText("lineage-alert", data?.lineage?.playbook_matches_ledger === true
    ? "Playbook hash matches the ledger and manifest."
    : "PLAYBOOK LINEAGE MISMATCH · current root playbook differs from ledger and manifest.");

  renderPillars(Array.isArray(data?.pillars) ? data.pillars : [], total, verified);
  renderAgentSnapshot(data?.agent_snapshot, age);
  renderEvidence(Array.isArray(data?.evidence) ? data.evidence : []);
  setText("footer-source", "Source: timestamped local evidence snapshot · manual refresh");
  setText("freshness-note", stale ? "Evidence snapshot is stale; refresh status.json" : "Evidence snapshot age is current · worker snapshot has its own 90 s expiry");
}

async function loadSnapshot() {
  try {
    const response = await fetch(SNAPSHOT_URL, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    render(data);
  } catch (error) {
    setText("system-state", "SNAPSHOT UNAVAILABLE");
    setText("freshness-note", `Could not read the local evidence snapshot: ${error.message}`);
    setText("agent-observability", "NOT OBSERVABLE");
    setText("agent-note", "No live agent feed is connected. Worker activity is not observable.");
  }
}

loadSnapshot();
window.setInterval(loadSnapshot, REFRESH_MS);
