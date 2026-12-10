# Incident Assistant — chat front end for the autonomous incident-management
# agent. It streams the agent workflow, shows failed jobs as clickable cards,
# lets the user pick which jobs become incidents, asks for approval, then
# creates the incidents. Conversations are saved locally so past chats can be
# reopened from the sidebar.

import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, NotRequired, TypedDict

import requests
import streamlit as st
from databricks.sdk import WorkspaceClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

TABLE = "workspace.default.job_error_details"
WAREHOUSE_ID = os.environ.get("DATABRICKS_WAREHOUSE_ID", "ee3f494974d1e899")
SNOW_INSTANCE = "https://dev504296.service-now.com"
SNOW_SCOPE = "snow_details"
THREAD_DIR = "/tmp/incident_agent_threads"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
GREETING_RE = re.compile(r"^\s*(hi|hiya|hello|hey|menu|help)\b", re.IGNORECASE)
YES_WORDS = {"yes", "y", "yep", "yeah", "create", "approve", "approved", "ok"}
NO_WORDS = {"no", "n", "nope", "skip", "later", "cancel", "none"}

GREETING = (
    "Hi 👋 I'm your **Incident Assistant**. I keep an eye on failed Databricks "
    "jobs and help you raise incidents for them.\n\n"
    "Try asking:\n"
    "- *“Show me the failed jobs”*\n"
    "- *“Any jobs failing right now?”*\n\n"
    "I'll show the failures with full, copyable details — you pick the jobs, "
    "review my notes, and approve before anything is raised."
)

_SNOW_CREDS: Any = None  # None = not tried yet, False = unavailable


def clean(value: Any) -> Any:
    """Strip ANSI escape codes so error traces render readably."""
    return ANSI_RE.sub("", value) if isinstance(value, str) else value


def run_sql(statement: str) -> list[dict[str, Any]]:
    """Run a SQL statement on the configured warehouse; return rows as dicts."""
    w = WorkspaceClient()
    resp = w.statement_execution.execute_statement(
        statement=statement,
        warehouse_id=WAREHOUSE_ID,
        wait_timeout="50s",
    )

    def state_name() -> str:
        # The SDK returns a StatementState enum, not a string — a direct
        # comparison with "SUCCEEDED" always fails, so normalize via .value.
        state = resp.status.state
        return state.value if hasattr(state, "value") else str(state)

    # A stopped serverless warehouse auto-starts on the first query: poll until done.
    deadline = time.time() + 240
    while state_name() in ("PENDING", "RUNNING") and time.time() < deadline:
        time.sleep(2)
        resp = w.statement_execution.get_statement(resp.statement_id)
    if state_name() != "SUCCEEDED":
        error = getattr(resp.status, "error", None)
        detail = f": {error.message}" if error else ""
        raise RuntimeError(f"Statement ended in state {state_name()}{detail}")

    # UPDATE/DELETE statements return no result set.
    if getattr(resp, "manifest", None) is None or resp.manifest.schema is None:
        return []

    columns = [c.name for c in resp.manifest.schema.columns]

    def parse(value):
        if value is None:
            return None
        try:
            return json.loads(value)
        except ValueError:
            return value

    rows = []
    data_array = resp.result.data_array if getattr(resp, "result", None) else None
    for row in data_array or []:
        rows.append({col: parse(val) for col, val in zip(columns, row)})
    return rows


# ----- ServiceNow helpers -----


def get_snow_credentials():
    """Read ServiceNow credentials from the workspace secret scope (or None)."""
    global _SNOW_CREDS
    if _SNOW_CREDS is None:
        try:
            w = WorkspaceClient()
            _SNOW_CREDS = (
                w.dbutils.secrets.get(SNOW_SCOPE, "username"),
                w.dbutils.secrets.get(SNOW_SCOPE, "password"),
            )
        except Exception:  # noqa: BLE001 - fall back to simulated incidents
            _SNOW_CREDS = False
    return _SNOW_CREDS if _SNOW_CREDS else None


def create_servicenow_incident(job: dict[str, Any]) -> dict[str, Any]:
    """Create one ServiceNow incident for a failed job row."""
    short_description = (
        f"Databricks job failed: {job.get('job_name', '')} (run {job.get('run_id', '')})"
    )
    description = "\n".join(
        [
            f"Job: {job.get('job_name', '')} (job_id {job.get('job_id', '')})",
            f"Failed task: {job.get('task_key', '')}",
            f"Run: {job.get('run_id', '')}",
            f"Notebook: {job.get('notebook_path', '') or '-'}",
            f"Git: {job.get('git_url', '') or '-'} (branch {job.get('git_branch', '') or '-'})",
            "",
            "Error:",
            str(clean(job.get("error_message", "")))[:4000],
            "",
            "Trace (excerpt):",
            str(clean(job.get("error_trace", "")))[:4000],
        ]
    )
    if job.get("job_url"):
        description += f"\n\nDatabricks run: {job['job_url']}"

    creds = get_snow_credentials()
    if creds is None:
        return {
            "number": f"SIM-{uuid.uuid4().hex[:8].upper()}",
            "created": False,
            "note": "simulated — the app cannot read the ServiceNow credentials yet",
        }
    username, password = creds
    response = requests.post(
        f"{SNOW_INSTANCE}/api/now/table/incident",
        auth=(username, password),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        json={
            "short_description": short_description[:200],
            "description": description,
            "impact": "3",
            "urgency": "3",
        },
        timeout=30,
    )
    response.raise_for_status()
    incident = response.json()["result"]
    return {"number": incident["number"], "sys_id": incident["sys_id"], "created": True}


# ----- Agent state -----


class AgentState(TypedDict):
    question: str

    data: NotRequired[list[dict[str, Any]]]
    selected_jobs: NotRequired[list[str]]

    recommendation: NotRequired[str]
    human_approval: NotRequired[bool]

    incident_map: NotRequired[dict[str, str]]
    incident_status: NotRequired[str]
    update_notes: NotRequired[list[str]]
    table_updated: NotRequired[bool]


# ----- Graph nodes -----


def fetch_failed_jobs(state: AgentState):
    jobs = run_sql(f"SELECT * FROM {TABLE} WHERE status = 'N' ORDER BY job_name, task_key")
    return {"data": jobs}


def route_after_fetch(state: AgentState):
    return "select_jobs_for_incident" if state.get("data") else END


def select_jobs_for_incident(state: AgentState):
    rows = state.get("data") or []

    # Group task rows by job so each job gets one card and (at most) one incident.
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        jid = str(row.get("job_id", ""))
        job = grouped.setdefault(
            jid,
            {
                "job_id": jid,
                "job_name": row.get("job_name", ""),
                "job_url": row.get("job_url", ""),
                "git_url": row.get("git_url", ""),
                "git_branch": row.get("git_branch", ""),
                "run_ids": [],
                "task_errors": {},
                "error_trace": "",
            },
        )
        run_id = str(row.get("run_id", ""))
        if run_id and run_id not in job["run_ids"]:
            job["run_ids"].append(run_id)
        task = row.get("task_key")
        if task:
            job["task_errors"][task] = clean(row.get("error_message", ""))
        if not job["error_trace"] and row.get("error_trace"):
            job["error_trace"] = clean(row["error_trace"])

    options = []
    for job in grouped.values():
        job["failed_run_count"] = len(job["run_ids"])
        options.append(job)

    decision = interrupt({"type": "job_selection", "jobs": options})

    if isinstance(decision, (list, tuple)):
        selected = [str(j).strip() for j in decision if str(j).strip()]
    else:
        text = str(decision or "").strip()
        if text.lower() in ("", "none", "skip", "not now"):
            selected = []
        else:
            selected = [part.strip() for part in text.split(",") if part.strip()]

    if "all" in [s.lower() for s in selected]:
        return {"selected_jobs": [job["job_id"] for job in options]}

    by_id = {job["job_id"] for job in options}
    by_name = {job["job_name"].lower(): job["job_id"] for job in options}
    resolved = []
    for entry in selected:
        if entry in by_id:
            resolved.append(entry)
        elif entry.lower() in by_name:
            resolved.append(by_name[entry.lower()])
    return {"selected_jobs": resolved}


def route_after_selection(state: AgentState):
    return "generate_recommendation" if state.get("selected_jobs") else "skip_incident"


def generate_recommendation(state: AgentState):
    rows = state.get("data") or []
    selected = set(state.get("selected_jobs") or [])

    seen: set[str] = set()
    blocks = []
    for row in rows:
        jid = str(row.get("job_id", ""))
        if jid not in selected or jid in seen:
            continue
        seen.add(jid)
        error = str(clean(row.get("error_message", "")) or "")
        if "NameError" in error:
            suggestion = "A variable was used before it was defined — check the failing line and define or import it."
        elif "SyntaxError" in error:
            suggestion = "There is a syntax error — check for a missing colon, bracket, or quote on the reported line."
        elif "timeout" in error.lower() or "TIMED_OUT" in error:
            suggestion = "The task timed out — review long-running steps or raise the task timeout."
        else:
            suggestion = "Review the full error trace for the failing step."
        url = row.get("job_url") or ""
        run_link = f" [· open the failing run]({url})" if url else ""
        blocks.append(
            f"**{row.get('job_name', '')}** (run `{row.get('run_id', '')}`){run_link}\n\n"
            f"- **Failed task:** `{row.get('task_key', '')}`\n"
            f"- **Error:** {error[:400]}\n"
            f"- **Suggested fix:** {suggestion}"
        )

    if not blocks:
        return {"recommendation": "No jobs were selected."}
    return {"recommendation": "\n\n---\n\n".join(blocks)}


def human_approval(state: AgentState):
    decision = interrupt(
        {
            "type": "approval",
            "question": "Would you like me to create the incident(s) for the selected jobs?",
            "recommendation": state.get("recommendation", ""),
        }
    )
    return {"human_approval": str(decision).strip().lower() in ("yes", "y", "true", "approve", "create", "ok")}


def route_approval(state: AgentState):
    return "create_incident" if state.get("human_approval") else "skip_incident"


def create_incident(state: AgentState):
    rows = state.get("data") or []
    selected = set(state.get("selected_jobs") or [])

    incident_map: dict[str, str] = {}
    for row in rows:
        jid = str(row.get("job_id", ""))
        if jid in selected and jid not in incident_map:
            try:
                result = create_servicenow_incident(row)
                if result.get("created"):
                    incident_map[jid] = result["number"]
                else:
                    incident_map[jid] = f"{result['number']} ({result.get('note', '')})"
            except Exception as exc:  # noqa: BLE001 - one bad job shouldn't stop the rest
                incident_map[jid] = f"FAILED ({exc})"

    return {"incident_map": incident_map, "incident_status": "created"}


def skip_incident(state: AgentState):
    return {"incident_status": "skipped"}


def sql_literal(value: Any) -> str:
    return "'" + str(value).replace("'", "") + "'"


def update_table(state: AgentState):
    rows = state.get("data") or []
    selected = set(state.get("selected_jobs") or [])
    approved = bool(state.get("human_approval"))
    incident_map = state.get("incident_map") or {}

    in_scope = {
        str(row.get("job_id", ""))
        for row in rows
        if (not selected) or str(row.get("job_id", "")) in selected
    }
    if not in_scope:
        return {}

    new_status = "P" if approved else "S"
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    failures = []
    for jid in in_scope:
        if approved:
            incident_no = incident_map.get(jid, "") or "incident_created"
        else:
            incident_no = "incident_skipped"
        statement = (
            f"UPDATE {TABLE} SET status = {sql_literal(new_status)}, "
            f"incident_no = {sql_literal(incident_no)}, "
            f"actioned_at = {sql_literal(now)} "
            f"WHERE job_id = {sql_literal(jid)} AND status = 'N'"
        )
        try:
            run_sql(statement)
        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
            failures.append(f"Could not update the tracking table for job_id {jid}: {exc}")

    result: dict[str, Any] = {"update_notes": failures}
    if not failures:
        result["table_updated"] = True
    return result


def build_workflow():
    graph = StateGraph(AgentState)

    graph.add_node("fetch_failed_jobs", fetch_failed_jobs)
    graph.add_node("select_jobs_for_incident", select_jobs_for_incident)
    graph.add_node("generate_recommendation", generate_recommendation)
    graph.add_node("human_approval", human_approval)
    graph.add_node("create_incident", create_incident)
    graph.add_node("skip_incident", skip_incident)
    graph.add_node("update_table", update_table)

    graph.add_edge(START, "fetch_failed_jobs")
    graph.add_conditional_edges(
        "fetch_failed_jobs",
        route_after_fetch,
        {"select_jobs_for_incident": "select_jobs_for_incident", END: END},
    )
    graph.add_edge("select_jobs_for_incident", "generate_recommendation")
    graph.add_conditional_edges(
        "select_jobs_for_incident",
        route_after_selection,
        {
            "generate_recommendation": "generate_recommendation",
            "skip_incident": "skip_incident",
        },
    )
    graph.add_edge("generate_recommendation", "human_approval")
    graph.add_conditional_edges(
        "human_approval",
        route_approval,
        {"create_incident": "create_incident", "skip_incident": "skip_incident"},
    )
    graph.add_edge("create_incident", "update_table")
    graph.add_edge("skip_incident", "update_table")
    graph.add_edge("update_table", END)

    return graph.compile(checkpointer=InMemorySaver())


# ----- Streamlit UI -----

st.set_page_config(page_title="Incident Assistant", page_icon="🛠️", layout="wide")


def save_thread() -> None:
    """Persist the current conversation locally so it can be reopened."""
    try:
        os.makedirs(THREAD_DIR, exist_ok=True)
        payload = {
            "id": st.session_state.thread_id,
            "title": st.session_state.thread_title,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "messages": st.session_state.messages,
        }
        path = os.path.join(THREAD_DIR, f"{st.session_state.thread_id}.json")
        with open(path, "w") as fh:
            json.dump(payload, fh)
    except OSError:
        pass  # best-effort local saving


def load_threads() -> list[dict[str, Any]]:
    """Return saved conversations, most recent first."""
    try:
        paths = [
            os.path.join(THREAD_DIR, name)
            for name in os.listdir(THREAD_DIR)
            if name.endswith(".json")
        ]
        paths.sort(key=os.path.getmtime, reverse=True)
        threads = []
        for path in paths[:20]:
            try:
                with open(path) as fh:
                    threads.append(json.load(fh))
            except (OSError, ValueError):
                continue
        return threads
    except OSError:
        return []


def new_conversation() -> None:
    """Start a fresh conversation with the welcome message."""
    st.session_state.thread_id = f"chat-{uuid.uuid4().hex[:12]}"
    st.session_state.messages = [
        {"role": "assistant", "kind": "greeting", "content": GREETING}
    ]
    st.session_state.pending = None
    st.session_state.selected_job_ids = []
    st.session_state.thread_title = "New conversation"
    save_thread()


if "workflow" not in st.session_state:
    st.session_state.workflow = build_workflow()
if "thread_id" not in st.session_state:
    new_conversation()


def stream_graph(payload: Any) -> dict[str, Any]:
    """Run or resume the workflow, streaming progress while it goes."""
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    outcome: dict[str, Any] = {"interrupt": None, "final": {}}
    with st.chat_message("assistant", avatar="🤖"):
        with st.status("Working…", expanded=True) as status:
            for chunk in st.session_state.workflow.stream(payload, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        outcome["interrupt"] = update[0].value
                        st.write("⏸ Waiting for your decision…")
                    elif isinstance(update, dict):
                        outcome["final"].update(update)
                        st.write(f"✅ {node.replace('_', ' ')}")
            label = "Paused for your input" if outcome["interrupt"] else "Done"
            status.update(label=label, state="complete", expanded=False)
    # The checkpointer holds the authoritative state.
    try:
        values = st.session_state.workflow.get_state(config).values
        if values:
            outcome["final"] = values
    except Exception:  # noqa: BLE001 - the merged updates are a good fallback
        pass
    return outcome


def process_outcome(outcome: dict[str, Any]) -> None:
    """Turn a finished (or paused) run into chat messages, then rerun."""
    messages = st.session_state.messages
    state = outcome.get("final") or {}
    inter = outcome.get("interrupt")
    pending = None

    if inter and inter.get("type") == "job_selection":
        jobs = inter.get("jobs", [])
        messages.append(
            {
                "role": "assistant",
                "kind": "jobs_found",
                "content": (
                    f"I found **{len(jobs)} job(s) with failed runs**. Click "
                    "**Select** on the jobs you want to raise incidents for — each "
                    "card has full, copyable details. Then confirm at the bottom."
                ),
                "jobs": jobs,
            }
        )
        pending = "job_selection"
    elif inter and inter.get("type") == "approval":
        messages.append(
            {
                "role": "assistant",
                "kind": "recommendation",
                "content": state.get("recommendation", ""),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "kind": "approval_prompt",
                "content": "Would you like me to create the incident(s) for the selected jobs?",
            }
        )
        pending = "approval"
    elif not state.get("data") and not state.get("incident_status"):
        messages.append(
            {
                "role": "assistant",
                "kind": "info",
                "content": "I checked the tracking table — there are **no new failed jobs** right now. 🎉",
            }
        )
    elif state.get("incident_status") == "created":
        imap = state.get("incident_map") or {}
        sel = set(state.get("selected_jobs") or [])
        lines = [
            f"- **{row.get('job_name', '')}** → incident `{imap.get(str(row.get('job_id', '')), 'n/a')}`"
            for row in state.get("data") or []
            if str(row.get("job_id", "")) in sel
        ]
        messages.append(
            {
                "role": "assistant",
                "kind": "incidents_created",
                "content": "**Incidents raised:**\n\n" + "\n".join(lines),
            }
        )
    else:
        messages.append(
            {
                "role": "assistant",
                "kind": "info",
                "content": "Okay — no incidents were created. The failed jobs stay flagged for review.",
            }
        )

    if state.get("table_updated"):
        messages.append(
            {
                "role": "assistant",
                "kind": "info",
                "content": "Tracking table updated — statuses and incident numbers recorded.",
            }
        )
    for note in state.get("update_notes") or []:
        messages.append({"role": "assistant", "kind": "warning", "content": note})

    st.session_state.pending = pending
    save_thread()
    st.rerun()


def safe_stream(payload: Any) -> None:
    """Stream the workflow and surface any failure in the chat."""
    try:
        outcome = stream_graph(payload)
    except Exception as exc:  # noqa: BLE001 - surface any failure to the user
        st.session_state.messages.append(
            {"role": "assistant", "kind": "warning", "content": f"The agent run failed: {exc}"}
        )
        st.session_state.pending = None
        save_thread()
        st.rerun()
        return
    process_outcome(outcome)


def job_details_text(job: dict[str, Any]) -> str:
    """Plain-text detail block for a job card (copyable from the chat)."""
    lines = [
        "=" * 62,
        f"Job            : {job.get('job_name', '')}",
        f"Failed runs    : {job.get('failed_run_count', 0)} (run ids: {', '.join(job.get('run_ids', []))})",
        f"Git repository : {job.get('git_url', '') or '-'}",
        f"Git branch     : {job.get('git_branch', '') or '-'}",
        f"Databricks run : {job.get('job_url', '') or '-'}",
        "=" * 62,
        "",
    ]
    tasks = job.get("task_errors") or {}
    if tasks:
        lines.append("Failed tasks")
        lines.append("-" * 62)
        for task, error in tasks.items():
            lines.append(f"* {task}")
            lines.append(f"    {str(error)[:500]}")
        lines.append("")
    trace = job.get("error_trace", "")
    if trace:
        lines.append("Error trace (excerpt)")
        lines.append("-" * 62)
        lines.append(str(trace)[:4000])
    return "\n".join(lines)


def toggle_job(job_id: str) -> None:
    selected = st.session_state.selected_job_ids
    if job_id in selected:
        selected.remove(job_id)
    else:
        selected.append(job_id)


def render_job_cards(jobs: list[dict[str, Any]], interactive: bool) -> None:
    selected = st.session_state.selected_job_ids
    for job in jobs:
        with st.container(border=True):
            head, action = st.columns([5, 1])
            with head:
                st.markdown(
                    f"**{job['job_name']}** — {job['failed_run_count']} failed run(s)"
                )
                meta = []
                if job.get("git_branch"):
                    meta.append(f"branch `{job['git_branch']}`")
                if job.get("git_url"):
                    meta.append(f"[repository]({job['git_url']})")
                if job.get("job_url"):
                    meta.append(f"[open failing run]({job['job_url']})")
                if meta:
                    st.caption(" · ".join(meta))
                first_error = next(iter((job.get("task_errors") or {}).values()), "")
                if first_error:
                    st.markdown(f"**Error:** {str(first_error)[:300]}")
                with st.expander("📋 View full details (copy available)"):
                    st.code(job_details_text(job), language=None)
            with action:
                if interactive:
                    is_selected = job["job_id"] in selected
                    st.button(
                        "✓ Selected" if is_selected else "Select",
                        key=f"job_{job['job_id']}",
                        on_click=toggle_job,
                        args=(job["job_id"],),
                        type="primary" if is_selected else "secondary",
                        use_container_width=True,
                    )
    if interactive:
        confirm, skip = st.columns(2)
        count = len(selected)
        if confirm.button(
            f"Create incidents for selected ({count})",
            type="primary",
            disabled=(count == 0),
            use_container_width=True,
        ):
            chosen = list(selected)
            st.session_state.selected_job_ids = []
            # We are inside a chat message here, and Streamlit forbids
            # nesting chat messages — stash the payload and run it at the
            # end of the script, outside any chat message.
            st.session_state.pending_resume = Command(resume=chosen)
        if skip.button("Not now — skip all", use_container_width=True):
            st.session_state.selected_job_ids = []
            st.session_state.pending_resume = Command(resume="none")


def render_approval_prompt(msg: dict[str, Any], interactive: bool) -> None:
    st.markdown(msg["content"])
    if interactive:
        yes, no = st.columns(2)
        if yes.button("✅ Yes, create the incident(s)", type="primary", use_container_width=True):
            st.session_state.pending_resume = Command(resume="yes")
        if no.button("❌ No, skip", use_container_width=True):
            st.session_state.pending_resume = Command(resume="no")
    else:
        st.caption("_(from an earlier conversation — ask a new question to run this again)_")


def render_message(msg: dict[str, Any], is_last: bool) -> None:
    if msg.get("role") == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
        return

    with st.chat_message("assistant", avatar="🤖"):
        kind = msg.get("kind", "info")
        if kind == "jobs_found":
            st.markdown(msg["content"])
            render_job_cards(
                msg.get("jobs", []),
                interactive=is_last and st.session_state.pending == "job_selection",
            )
        elif kind == "approval_prompt":
            render_approval_prompt(
                msg, interactive=is_last and st.session_state.pending == "approval"
            )
        elif kind == "warning":
            st.warning(msg["content"])
        else:  # greeting, recommendation, incidents_created, info
            st.markdown(msg["content"])


st.title("🛠️ Incident Assistant")
st.caption("Failed Databricks jobs → analysis → ServiceNow incidents — you stay in control.")

with st.sidebar:
    st.header("🛠️ Incident Assistant")
    st.caption("Ask about failed jobs, pick the ones that need incidents, approve, done.")
    if st.button("➕ New conversation", type="primary", use_container_width=True):
        new_conversation()
        st.rerun()
    st.divider()
    st.subheader("Past conversations")
    past = load_threads()
    if not past:
        st.caption("Conversations are saved automatically and appear here.")
    else:
        for meta in past:
            title = meta.get("title", "Conversation")
            if meta.get("id") == st.session_state.thread_id:
                st.button(f"🔹 {title}", key=f"open_{meta['id']}", disabled=True, use_container_width=True)
            else:
                if st.button(title, key=f"open_{meta['id']}", use_container_width=True):
                    st.session_state.thread_id = meta["id"]
                    st.session_state.messages = meta.get("messages", [])
                    st.session_state.thread_title = title
                    st.session_state.pending = None
                    st.session_state.selected_job_ids = []
                    st.rerun()

for index, msg in enumerate(st.session_state.messages):
    render_message(msg, is_last=(index == len(st.session_state.messages) - 1))

prompt = st.chat_input("Ask about failed jobs — e.g. “show me the failed jobs”")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    if st.session_state.thread_title == "New conversation":
        st.session_state.thread_title = prompt[:60]
    save_thread()

    if st.session_state.pending == "job_selection":
        text = prompt.strip().lower()
        if text in NO_WORDS:
            st.session_state.selected_job_ids = []
            safe_stream(Command(resume="none"))
        else:
            chosen = list(st.session_state.selected_job_ids) or [prompt]
            st.session_state.selected_job_ids = []
            safe_stream(Command(resume=chosen))
    elif st.session_state.pending == "approval":
        text = prompt.strip().lower()
        if text in YES_WORDS:
            safe_stream(Command(resume="yes"))
        elif text in NO_WORDS:
            safe_stream(Command(resume="no"))
        else:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "kind": "info",
                    "content": "Please answer **yes** to create the incidents or **no** to skip them.",
                }
            )
            save_thread()
            st.rerun()
    elif GREETING_RE.match(prompt):
        st.session_state.messages.append(
            {"role": "assistant", "kind": "greeting", "content": GREETING}
        )
        save_thread()
        st.rerun()
    else:
        safe_stream({"question": prompt})

# Run any button-triggered resume outside the chat-message context: the
# selection/approval buttons only stash their payload (streaming from inside
# a chat message raises "Chat messages cannot nested inside other chat
# messages"), so consume it here at top level.
if st.session_state.get("pending_resume"):
    payload = st.session_state.pending_resume
    st.session_state.pending_resume = None
    safe_stream(payload)
