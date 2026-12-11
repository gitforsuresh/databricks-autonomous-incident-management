"""Incident Assistant. Single-instance Streamlit app for Databricks Apps.
Environment: DATABRICKS_WAREHOUSE_ID, INCIDENT_TABLE, SNOW_INSTANCE,
SNOW_SCOPE, CHAT_DB_PATH (optional). Secret keys: username and password.
"""
import html
import json
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from typing import Any, NotRequired, TypedDict
from urllib.parse import urlparse

import requests
from anthropic import Anthropic
from tools.claude_tools import analyze_with_claude
import streamlit as st
from databricks.sdk import WorkspaceClient
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

st.set_page_config(page_title="AstraOps | Job Assistant", page_icon="🤖", layout="wide")
TABLE = os.getenv("INCIDENT_TABLE", "workspace.default.job_error_details")
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID", "ee3f494974d1e899")
SNOW_INSTANCE = os.getenv("SNOW_INSTANCE", "https://dev504296.service-now.com").rstrip("/")
SNOW_SCOPE = os.getenv("SNOW_SCOPE", "snow_details")
DB_PATH = os.getenv("CHAT_DB_PATH", "/tmp/incident_assistant.sqlite3")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
ACTIONS = {
    "failed": "Would you like to know the failed job details?",
    "long": "Would you like to know the long-running jobs?",
    "incident": "Would you like to create a ServiceNow incident?",
}
YES = {"yes", "y", "approve", "approved", "create", "ok"}
NO = {"no", "n", "skip", "cancel", "none"}

st.markdown("""<style>
.stApp {background:#171717;color:#ececec;font-family:Inter,ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
[data-testid="stSidebar"] {background:#202020;border-right:1px solid #353535}
.block-container {max-width:1000px;padding-top:1.4rem;padding-bottom:6rem}
h1,h2,h3 {letter-spacing:-.035em}
[data-testid="stChatMessage"] {background:transparent;padding:.5rem .2rem}
[data-testid="stChatMessage"] p {line-height:1.65}
.stButton>button {border-radius:13px;border:1px solid #444;background:#292929;color:#f3f3f3}
.stButton>button:hover {border-color:#10a37f;color:#dfffee}
.stButton>button[kind="primary"] {background:#0e8f70;border-color:#0e8f70;color:white}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:16px!important;background:#232323;border-color:#383838!important}
[data-testid="stExpander"] {background:#242424;border-radius:12px}
[data-testid="stChatInput"] {border-radius:20px;overflow:hidden}
.brand {font-size:1.1rem;font-weight:700;letter-spacing:-.02em}
.brand span {display:inline-block;background:#10a37f;padding:4px 10px;border-radius:10px;margin-right:7px}
.hero {text-align:center;margin:3.5rem 0 1.7rem}
.hero h2 {font-size:2.05rem;font-weight:650;margin:.4rem 0}
.hero p {color:#b5b5b5}
.job-name {font-size:1.1rem;font-weight:650}
 .muted {color:#b0b0b0;font-size:.85rem}
.stApp {font-size:14px}
.block-container {max-width:1050px;padding-top:3.8rem;padding-bottom:5rem}
[data-testid="stChatMessage"] {padding:.3rem .15rem}
[data-testid="stChatMessage"] p {font-size:14px;line-height:1.5;margin-bottom:.4rem}
[data-testid="stChatMessage"] h3 {font-size:18px}
.stButton>button {font-size:13px;min-height:34px;padding:.3rem .65rem}
[data-testid="stSidebar"] button {font-size:12px!important}
[data-testid="stCaptionContainer"] p {font-size:12px!important}
.job-name {font-size:16px;font-weight:650}
.hero h2 {font-size:27px}
.hero p {font-size:14px}
.action-title {font-size:12px;font-weight:650;color:#a7b7b2;letter-spacing:.05em}

</style>""", unsafe_allow_html=True)


def clean(value):
    return ANSI.sub("", str(value or ""))


def link(value):
    value = str(value or "")
    parsed = urlparse(value)
    return value if parsed.scheme == "https" and parsed.netloc else None


def sql_literal(value):
    return "'" + str(value).replace("'", "''") + "'"


@st.cache_resource
def backend():
    """Single process and single SQLite connection, shared by UI and checkpoint saver."""
    os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS chats
        (id TEXT PRIMARY KEY, title TEXT, updated TEXT, messages TEXT, workflow_id TEXT)""")
    conn.commit()
    return conn, build_graph(SqliteSaver(conn))


def save_chat():
    conn, _ = backend()
    ss = st.session_state
    conn.execute("""INSERT INTO chats(id,title,updated,messages,workflow_id)
        VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
        title=excluded.title,updated=excluded.updated,
        messages=excluded.messages,workflow_id=excluded.workflow_id""",
        (ss.chat_id, ss.title, datetime.now(timezone.utc).isoformat(),
         json.dumps(ss.messages, default=str), ss.workflow_id))
    conn.commit()


def fresh_chat():
    ss = st.session_state
    ss.chat_id = uuid.uuid4().hex
    ss.workflow_id = uuid.uuid4().hex
    ss.title = "New chat"
    ss.messages = []
    ss.pending = None
    ss.selected = []
    ss.queued = None
    save_chat()


def open_chat(cid):
    conn, graph = backend()
    row = conn.execute("SELECT title,messages,workflow_id FROM chats WHERE id=?", (cid,)).fetchone()
    if not row:
        return
    ss = st.session_state
    ss.chat_id, ss.title, ss.messages = cid, row[0], json.loads(row[1])
    ss.workflow_id = row[2] or uuid.uuid4().hex
    ss.selected, ss.queued = [], None
    snapshot = graph.get_state({"configurable": {"thread_id": ss.workflow_id}})
    ss.pending = None
    for task in getattr(snapshot, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            if isinstance(intr.value, dict):
                ss.pending = intr.value.get("type")
                break


def delete_chat(cid):
    conn, _ = backend()
    conn.execute("DELETE FROM chats WHERE id=?", (cid,))
    conn.commit()
    # Conversation is removed from the sidebar; checkpoint data is retained until cleanup.
    if cid == st.session_state.chat_id:
        fresh_chat()


def add(role, kind, **kwargs):
    st.session_state.messages.append({"role": role, "kind": kind, **kwargs})
    save_chat()


def run_sql(query):
    client = WorkspaceClient()
    response = client.statement_execution.execute_statement(
        statement=query, warehouse_id=WAREHOUSE_ID, wait_timeout="50s")

    def status():
        value = response.status.state
        return value.value if hasattr(value, "value") else str(value)

    deadline = time.monotonic() + 240
    while status() in ("PENDING", "RUNNING") and time.monotonic() < deadline:
        time.sleep(2)
        response = client.statement_execution.get_statement(response.statement_id)
    if status() != "SUCCEEDED":
        error = getattr(response.status, "error", None)
        raise RuntimeError(f"Data query {status()}: {getattr(error, 'message', '')}")
    manifest = getattr(response, "manifest", None)
    if not manifest or not manifest.schema:
        return []
    columns = [c.name for c in manifest.schema.columns]
    data = []
    result = getattr(response, "result", None)
    if result:
        data.extend(result.data_array or [])
        idx = getattr(result, "next_chunk_index", None)
        while idx is not None:
            chunk = client.statement_execution.get_statement_result_chunk_n(
                statement_id=response.statement_id, chunk_index=idx)
            data.extend(chunk.data_array or [])
            idx = getattr(chunk, "next_chunk_index", None)
    return [dict(zip(columns, row)) for row in data]


def group_failed(rows):
    grouped = {}
    for row in rows:
        jid = str(row.get("job_id") or "")
        if not jid:
            continue
        job = grouped.setdefault(jid, {
            "job_id": jid, "job_name": row.get("job_name") or f"Job {jid}",
            "job_url": row.get("job_url") or "", "git_url": row.get("git_url") or "",
            "git_branch": row.get("git_branch") or "", "runs": [], "failures": [],
            "task_run_ids": [],
        })
        parent_run = str(row.get("job_run_id") or row.get("run_id") or "")
        task_run = str(row.get("run_id") or "")
        if parent_run and parent_run not in job["runs"]:
            job["runs"].append(parent_run)
        if task_run and task_run not in job["task_run_ids"]:
            job["task_run_ids"].append(task_run)
        job["failures"].append({
            "run_id": parent_run, "task_key": row.get("task_key") or "",
            "notebook_path": row.get("notebook_path") or "",
            "error_message": clean(row.get("error_message")),
            "error_trace": clean(row.get("error_trace")),
        })
        for key in ("job_url", "git_url", "git_branch"):
            if not job[key] and row.get(key):
                job[key] = row[key]
    return list(grouped.values())


def recommendation(error):
    error = clean(error)
    if "NameError" in error:
        return "Check whether the variable is defined or imported before use."
    if "SyntaxError" in error:
        return "Inspect the failing line for missing colons, brackets or quotes."
    if "timeout" in error.lower():
        return "Review slow operations and task timeout settings."
    return "Review the full error trace and relevant source code."


def notes_for(job):
    return "\n\n".join(
        f"Run: {f['run_id']} | Task: {f['task_key']}\n"
        f"Error: {f['error_message'][:1500]}\n"
        f"Suggestion: {recommendation(f['error_message'])}"
        for f in job["failures"])


def create_incident(job, notes):
    client = WorkspaceClient()
    username = client.dbutils.secrets.get(SNOW_SCOPE, "username")
    password = client.dbutils.secrets.get(SNOW_SCOPE, "password")
    if not username or not password:
        raise RuntimeError("ServiceNow credentials not available")
    details = [
        f"Job: {job['job_name']} (ID {job['job_id']})",
        f"Failed parent runs: {', '.join(job['runs'])}",
        f"Repository: {job['git_url'] or '-'}", f"Branch: {job['git_branch'] or '-'}",
        f"Databricks run URL: {job['job_url'] or '-'}", "", "Failed tasks:",
    ]
    for failure in job["failures"]:
        details.extend([
            f"Run: {failure['run_id']} | Task: {failure['task_key']}",
            f"Notebook: {failure['notebook_path'] or '-'}",
            f"Error: {failure['error_message'][:4000]}",
            f"Trace: {failure['error_trace'][:4000]}", "",
        ])
    response = requests.post(
        f"{SNOW_INSTANCE}/api/now/table/incident",
        auth=(username, password),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        json={
            "short_description": f"Databricks job failed: {job['job_name']}"[:160],
            "description": "\n".join(details),
            "work_notes": "Claude AI root-cause analysis and recommendations:\n\n" + notes
                          + "\n\nPlease validate before implementing.",
            "impact": "3", "urgency": "3",
        }, timeout=30)
    response.raise_for_status()
    result = response.json()["result"]
    return {"number": result["number"], "sys_id": result["sys_id"]}


class State(TypedDict):
    action: str
    jobs: NotRequired[list[dict[str, Any]]]
    selected: NotRequired[list[str]]
    notes: NotRequired[dict[str, str]]
    approved: NotRequired[bool]
    created: NotRequired[dict[str, dict[str, str]]]
    errors: NotRequired[dict[str, str]]
    update_errors: NotRequired[list[str]]
    wants_incident: NotRequired[bool]
    wants_claude: NotRequired[bool]
    analysis_errors: NotRequired[dict[str, str]]
    long_analysis: NotRequired[str]


def fetch_failed(state: State):
    rows = run_sql(f"SELECT * FROM {TABLE} WHERE status='N' AND run_status='FAILED' "
                   "AND task_key <> 'long_running' ORDER BY job_name, job_id, run_id")
    return {"jobs": group_failed(rows)}


def fetch_long(state: State):
    return {"jobs": run_sql(f"SELECT * FROM {TABLE} WHERE status='N' "
                            "AND run_status='LONG_RUNNING' ORDER BY start_time")}


def route_start(state: State):
    return "fetch_long" if state["action"] == "long" else "fetch_failed"


def route_failed(state: State):
    if not state.get("jobs"):
        return END
    return "select_jobs" if state["action"] == "incident" else "ask_incident"


def ask_incident(state: State):
    decision = interrupt({"type": "incident_question", "jobs": state.get("jobs") or [],
                          "question": "Would you like to create a ServiceNow incident?"})
    return {"wants_incident": str(decision).strip().lower() in YES}


def route_incident_question(state: State):
    return "select_jobs" if state.get("wants_incident") else END


def select_jobs(state: State):
    choice = interrupt({"type": "selection", "jobs": state.get("jobs") or []})
    valid_ids = {j["job_id"] for j in state["jobs"]}
    names = {j["job_name"].lower(): j["job_id"] for j in state["jobs"]}
    entries = choice if isinstance(choice, (list, tuple)) else str(choice or "").split(",")
    selected = []
    for entry in entries:
        item = str(entry).strip()
        jid = item if item in valid_ids else names.get(item.lower())
        if jid and jid not in selected:
            selected.append(jid)
    return {"selected": selected}


def route_selection(state: State):
    return "make_notes" if state.get("selected") else END


def make_notes(state: State):
    selected = set(state.get("selected") or [])
    notes, errors = {}, {}
    for job in state.get("jobs") or []:
        jid = job["job_id"]
        if jid not in selected:
            continue
        # Claude receives all task errors and traces for this selected job.
        job_context = {
            "job_id": jid,
            "job_name": job["job_name"],
            "git_url": job.get("git_url"),
            "git_branch": job.get("git_branch"),
            "job_url": job.get("job_url"),
            "notebook_path": job["failures"][0].get("notebook_path") if job["failures"] else "",
            "error_message": job["failures"][0].get("error_message") if job["failures"] else "",
            "error_messages": [f["error_message"] for f in job["failures"]],
            "error_trace": "\n\n".join(
                f"Run {f['run_id']} / Task {f['task_key']}\n{f['error_trace']}"
                for f in job["failures"]
            )[:12000],
        }
        try:
            result = analyze_with_claude(job_context, max_rounds=6, max_calls=12)
            analysis = str(result.get("analysis") or "").strip()
            if not result.get("complete") or not analysis:
                raise RuntimeError("Claude did not complete its investigation")
            notes[jid] = analysis
        except Exception as exc:
            errors[jid] = str(exc)
    return {"notes": notes, "analysis_errors": errors}


def route_after_notes(state: State):
    return "approve" if state.get("notes") else END


def ask_long_claude(state: State):
    choice = interrupt({"type": "long_claude_question",
                        "question": "Would you like Claude's recommendations for these long-running jobs?"})
    return {"wants_claude": str(choice).strip().lower() in YES}


def route_long_claude(state: State):
    return "analyze_long" if state.get("wants_claude") else END


def analyze_long(state: State):
    # Long-running jobs are not necessarily failed. Do not use the failure-specific prompt.
    jobs = state.get("jobs") or []
    if not jobs:
        return {"long_analysis": "No long-running jobs found."}
    client = WorkspaceClient()
    key = client.dbutils.secrets.get("anthropic_details", "api_key")
    model = os.getenv("ANTHROPIC_MODEL")
    if not model:
        raise ValueError("ANTHROPIC_MODEL must be configured")
    rows = [{k: row.get(k) for k in ("job_id", "job_name", "run_id", "start_time",
            "state_message", "job_url", "run_status")} for row in jobs[:20]]
    response = Anthropic(api_key=key).messages.create(
        model=model, max_tokens=1500,
        system=("You are a Databricks operations analyst. These are historical long-running "
                "alerts, not verified live states. Recommend evidence-based diagnostic steps "
                "for execution delays, resource contention, and dependencies. Do not invent "
                "root causes or claim to have checked live systems."),
        messages=[{"role": "user", "content": json.dumps(rows, default=str)}],
    )
    text = "\n".join(b.text for b in response.content if b.type == "text")
    return {"long_analysis": text or "No analysis returned."}

def approve(state: State):
    decision = interrupt({"type": "approval", "notes": state.get("notes") or {}})
    return {"approved": str(decision).strip().lower() in YES}


def route_approval(state: State):
    return "create_incidents" if state.get("approved") else END


def create_incidents(state: State):
    created, errors = {}, {}
    selected = set(state.get("selected") or [])
    for job in state.get("jobs") or []:
        if job["job_id"] not in selected:
            continue
        if job["job_id"] not in (state.get("notes") or {}):
            errors[job["job_id"]] = (state.get("analysis_errors") or {}).get(
                job["job_id"], "No Claude analysis available")
            continue
        try:
            created[job["job_id"]] = create_incident(job, state["notes"].get(job["job_id"], ""))
        except Exception as exc:
            errors[job["job_id"]] = str(exc)
    return {"created": created, "errors": errors}


def update_tracking(state: State):
    failures = []
    for jid, record in (state.get("created") or {}).items():
        job = next(j for j in state["jobs"] if j["job_id"] == jid)
        task_ids = [int(r) for r in job["task_run_ids"] if str(r).isdigit()]
        if not task_ids:
            failures.append(f"No task run IDs available for {job['job_name']}")
            continue
        statement = (
            f"UPDATE {TABLE} SET status='P', incident_no={sql_literal(record['number'])}, "
            "actioned_at=current_timestamp() "
            f"WHERE job_id={int(jid)} AND run_id IN ({','.join(map(str, task_ids))}) "
            "AND status='N' AND run_status='FAILED' AND task_key <> 'long_running'"
        )
        try:
            run_sql(statement)
        except Exception as exc:
            failures.append(f"Tracking update failed for {job['job_name']}: {exc}")
    return {"update_errors": failures}


def build_graph(saver):
    graph = StateGraph(State)
    for name, node in [
        ("fetch_failed", fetch_failed), ("fetch_long", fetch_long),
        ("ask_incident", ask_incident), ("select_jobs", select_jobs), ("make_notes", make_notes),
        ("ask_long_claude", ask_long_claude), ("analyze_long", analyze_long),
        ("approve", approve), ("create_incidents", create_incidents),
        ("update_tracking", update_tracking),
    ]:
        graph.add_node(name, node)
    graph.add_conditional_edges(START, route_start, {"fetch_failed": "fetch_failed", "fetch_long": "fetch_long"})
    graph.add_conditional_edges("fetch_failed", route_failed,
                                {"select_jobs": "select_jobs", "ask_incident": "ask_incident", END: END})
    graph.add_conditional_edges("ask_incident", route_incident_question,
                                {"select_jobs": "select_jobs", END: END})
    graph.add_conditional_edges("fetch_long", lambda state: "ask_long_claude" if state.get("jobs") else END,
                                {"ask_long_claude": "ask_long_claude", END: END})
    graph.add_conditional_edges("ask_long_claude", route_long_claude,
                                {"analyze_long": "analyze_long", END: END})
    graph.add_edge("analyze_long", END)
    graph.add_conditional_edges("select_jobs", route_selection, {"make_notes": "make_notes", END: END})
    graph.add_conditional_edges("make_notes", route_after_notes,
                                {"approve": "approve", END: END})
    graph.add_conditional_edges("approve", route_approval, {"create_incidents": "create_incidents", END: END})
    graph.add_edge("create_incidents", "update_tracking")
    graph.add_edge("update_tracking", END)
    return graph.compile(checkpointer=saver)


def execute(payload):
    _, graph = backend()
    config = {"configurable": {"thread_id": st.session_state.workflow_id}}
    intr = None
    try:
        with st.status("Checking your workspace…", expanded=True) as progress:
            for chunk in graph.stream(payload, config=config, stream_mode="updates"):
                for node, value in chunk.items():
                    if node == "__interrupt__":
                        intr = value[0].value
                        st.write("Ready for your selection")
                    else:
                        labels = {
                            "fetch_failed": "Checked failed jobs",
                            "fetch_long": "Checked long-running jobs",
                            "make_notes": "Claude investigation completed",
                            "analyze_long": "Long-running analysis completed",
                            "create_incidents": "Submitted incident requests",
                            "update_tracking": "Updated tracking records",
                        }
                        if node in labels:
                            st.write(labels[node])
            progress.update(label="Ready" if intr else "Complete", state="complete", expanded=False)
        state = graph.get_state(config).values
        st.session_state.pending = None
        if intr and intr.get("type") == "long_claude_question":
            add("assistant", "long_claude_question", jobs=state.get("jobs") or [],
                text=intr["question"])
            st.session_state.pending = "long_claude_question"
        elif intr and intr.get("type") == "incident_question":
            add("assistant", "incident_question", jobs=intr["jobs"], text=intr["question"])
            st.session_state.pending = "incident_question"
        elif intr and intr.get("type") == "selection":
            add("assistant", "selection", jobs=intr["jobs"], text="Select the jobs you want to raise incidents for.")
            st.session_state.pending = "selection"
        elif intr and intr.get("type") == "approval":
            add("assistant", "approval", notes=intr["notes"],
                analysis_errors=state.get("analysis_errors") or {},
                text="Review Claude's findings before creating incidents.")
            st.session_state.pending = "approval"
        elif state.get("long_analysis"):
            add("assistant", "long_analysis", text=state["long_analysis"])
        elif state.get("action") == "long" and state.get("wants_claude") is False:
            add("assistant", "text", text="No Claude analysis requested. The long-running alerts remain available above.")
        elif state.get("action") == "incident" and state.get("selected") and not state.get("notes"):
            add("assistant", "analysis_error", errors=state.get("analysis_errors") or {})
        elif "created" in state:
            add("assistant", "results", created=state.get("created") or {},
                errors=state.get("errors") or {}, update_errors=state.get("update_errors") or [])
        elif state.get("action") == "failed" and state.get("wants_incident") is False:
            add("assistant", "text", text="Okay, no incident will be created. You can continue reviewing the jobs above.")
        elif state.get("action") == "failed":
            add("assistant", "failed", jobs=state.get("jobs") or [])
        elif state.get("action") == "long":
            add("assistant", "long", jobs=state.get("jobs") or [])
        elif state.get("action") == "incident" and not state.get("jobs"):
            add("assistant", "text", text="No pending failed jobs were found.")
        else:
            add("assistant", "text", text="No incidents were created. Your jobs remain available for review.")
    except Exception as exc:
        st.session_state.pending = None
        add("assistant", "error", text=f"I couldn't complete that request: {exc}")
    save_chat()
    st.rerun()


def start_action(action, show_user=True):
    if show_user:
        add("user", "text", text=ACTIONS[action])
    if st.session_state.title == "New chat":
        st.session_state.title = {
            "failed": "Failed job details", "long": "Long-running jobs",
            "incident": "Create ServiceNow incidents",
        }[action]
    st.session_state.workflow_id = uuid.uuid4().hex
    st.session_state.queued = {"action": action}
    save_chat()


def job_text(job):
    parts = [f"Job: {job['job_name']}", f"Job ID: {job['job_id']}",
             f"Failed runs: {', '.join(job['runs']) or '-'}",
             f"Git repository: {job['git_url'] or '-'}",
             f"Branch: {job['git_branch'] or '-'}", f"Run URL: {job['job_url'] or '-'}", ""]
    for failure in job["failures"]:
        parts.extend([f"Run: {failure['run_id']} | Task: {failure['task_key']}",
                      f"Notebook: {failure['notebook_path'] or '-'}",
                      f"Error: {failure['error_message']}",
                      f"Trace:\n{failure['error_trace']}", ""])
    return "\n".join(parts)


def job_card(job, key, selectable=False):
    jid = job["job_id"]
    with st.container(border=True):
        a, b = st.columns([5, 1.4])
        with a:
            st.markdown(f"<div class='job-name'>{html.escape(job['job_name'])}</div>", unsafe_allow_html=True)
            st.caption(f"Job {jid} · {len(job['runs'])} failed run(s) · {len(job['failures'])} task failure(s)")
        with b:
            if selectable:
                selected = jid in st.session_state.selected
                if st.button("✓ Selected" if selected else "+ Select", key=f"{key}_{jid}",
                             type="primary" if selected else "secondary", use_container_width=True):
                    if selected:
                        st.session_state.selected.remove(jid)
                    else:
                        st.session_state.selected.append(jid)
                    st.rerun()
        links = []
        if link(job.get("job_url")):
            links.append(f"[Open run]({job['job_url']})")
        if link(job.get("git_url")):
            links.append(f"[Repository]({job['git_url']})")
        if job.get("git_branch"):
            links.append(f"Branch `{job['git_branch']}`")
        if links:
            st.markdown(" · ".join(links))
        for failure in job["failures"][:2]:
            st.markdown(f"**{failure['task_key'] or 'Task'}**: {failure['error_message'][:250] or 'No error message'}")
        with st.expander("Full details and copy"):
            for failure in job["failures"]:
                st.markdown(f"**Run {failure['run_id']} · {failure['task_key']}**")
                st.write(failure["error_message"] or "No error message")
                if failure["error_trace"]:
                    st.code(failure["error_trace"], language=None)
            st.caption("Use the copy control on this block to copy all details.")
            st.code(job_text(job), language=None)


def long_card(row):
    name = str(row.get("job_name") or f"Job {row.get('job_id')}")
    with st.container(border=True):
        st.markdown(f"<div class='job-name'>{html.escape(name)}</div>", unsafe_allow_html=True)
        st.caption(f"Job {row.get('job_id')} · Run {row.get('run_id')} · Long-running at last ingestion")
        start = row.get("start_time")
        try:
            minutes = max(0, (time.time() * 1000 - int(start)) / 60000)
            st.write(f"Time since start: approximately **{minutes:.0f} minutes** (not live-verified)")
        except (TypeError, ValueError):
            pass
        st.write(row.get("state_message") or "Exceeded the configured threshold.")
        if link(row.get("job_url")):
            st.markdown(f"[Open job run]({row['job_url']})")
        st.code(f"Job: {name}\nJob ID: {row.get('job_id')}\nRun: {row.get('run_id')}\n"
                f"Recorded status: {row.get('run_status')}\nRun URL: {row.get('job_url') or '-'}", language=None)


def render(msg, index, last):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["text"])
        return
    # Use a supported emoji, not the non-emoji star glyph that caused the previous error.
    with st.chat_message("assistant", avatar="🤖"):
        kind = msg["kind"]
        if kind == "long_claude_question":
            st.markdown(f"### Long-running jobs\nFound **{len(msg['jobs'])}** record(s).")
            for row in msg["jobs"]:
                long_card(row)
            st.markdown(msg["text"])
            if last and st.session_state.pending == "long_claude_question":
                a, b = st.columns(2)
                with a:
                    if st.button("Yes, analyze", key=f"long_yes_{index}", type="primary", use_container_width=True):
                        st.session_state.queued = Command(resume="yes")
                with b:
                    if st.button("Not now", key=f"long_no_{index}", use_container_width=True):
                        st.session_state.queued = Command(resume="no")
        elif kind == "incident_question":
            st.markdown(f"### Failed jobs\nFound **{len(msg['jobs'])}** pending job(s).")
            for job in msg["jobs"]:
                job_card(job, f"review_{index}")
            st.markdown("**Would you like to create a ServiceNow incident for any of these jobs?**")
            if last and st.session_state.pending == "incident_question":
                a, b = st.columns(2)
                with a:
                    if st.button("Yes, select jobs", key=f"incident_yes_{index}", type="primary", use_container_width=True):
                        st.session_state.queued = Command(resume="yes")
                with b:
                    if st.button("Not now", key=f"incident_no_{index}", use_container_width=True):
                        st.session_state.queued = Command(resume="no")
        elif kind == "selection":
            st.markdown(msg["text"])
            for job in msg["jobs"]:
                job_card(job, f"select_{index}", selectable=last and st.session_state.pending == "selection")
            if last and st.session_state.pending == "selection":
                a, b = st.columns([2, 1])
                with a:
                    if st.button(f"Continue with selected ({len(st.session_state.selected)})", type="primary",
                                 disabled=not st.session_state.selected, use_container_width=True):
                        st.session_state.queued = Command(resume=list(st.session_state.selected))
                with b:
                    if st.button("Not now", use_container_width=True):
                        st.session_state.queued = Command(resume=[])
        elif kind == "approval":
            st.markdown(msg["text"])
            for jid, notes in msg["notes"].items():
                with st.container(border=True):
                    st.markdown(f"**Job {jid} · Suggested next steps**")
                    st.markdown(notes)
                    with st.expander("Copy complete analysis"):
                        st.code(notes, language=None)
            for jid, error in msg.get("analysis_errors", {}).items():
                st.warning(f"Job {jid}: Claude analysis unavailable ({error}). No incident will be created for this job.")
            st.caption("AI-generated findings require human validation.")
            if last and st.session_state.pending == "approval":
                a, b = st.columns([2, 1])
                with a:
                    if st.button("Approve and create incidents", type="primary", use_container_width=True):
                        st.session_state.queued = Command(resume="yes")
                with b:
                    if st.button("Cancel", use_container_width=True):
                        st.session_state.queued = Command(resume="no")
        elif kind == "failed":
            st.markdown(f"### Failed jobs\nFound **{len(msg['jobs'])}** pending job(s)." if msg["jobs"] else "No pending failed jobs found.")
            for job in msg["jobs"]:
                job_card(job, f"details_{index}")
        elif kind == "long":
            st.markdown(f"### Long-running jobs\nFound **{len(msg['jobs'])}** record(s) at the last ingestion." if msg["jobs"] else "No long-running records found.")
            for row in msg["jobs"]:
                long_card(row)
        elif kind == "long_analysis":
            st.markdown("### Claude recommendations for long-running jobs")
            st.markdown(msg["text"])
            with st.expander("Copy analysis"):
                st.code(msg["text"], language=None)
        elif kind == "analysis_error":
            st.warning("Claude could not complete the selected investigations. No incidents were created.")
            for jid, error in msg.get("errors", {}).items():
                st.caption(f"Job {jid}: {error}")
        elif kind == "results":
            st.markdown(f"### Incident results\n**{len(msg['created'])} created** · **{len(msg['errors'])} unsuccessful**")
            for jid, incident in msg["created"].items():
                st.success(f"Job {jid}: incident {incident['number']} created")
            for jid, error in msg["errors"].items():
                st.error(f"Job {jid}: {error}")
            for error in msg.get("update_errors", []):
                st.warning(error)
        elif kind == "error":
            st.error(msg["text"])
        else:
            st.markdown(msg.get("text", ""))


if "chat_id" not in st.session_state:
    fresh_chat()

with st.sidebar:
    st.markdown("<div class='brand'><span>✦</span> AstraOps Assistant</div>", unsafe_allow_html=True)
    if st.button("＋ New chat", use_container_width=True):
        fresh_chat()
        st.rerun()
    st.divider()
    st.caption("QUICK ACTIONS")
    for action, label in [("failed", "🔴 Failed jobs"), ("long", "⏳ Long-running"),
                          ("incident", "🛠️ Create incident")]:
        if st.button(label, key=f"sidebar_{action}", use_container_width=True,
                     disabled=bool(st.session_state.pending)):
            start_action(action)
    st.divider()
    st.caption("RECENT CHATS")
    conn, _ = backend()
    for cid, title in conn.execute("SELECT id,title FROM chats ORDER BY updated DESC LIMIT 40").fetchall():
        left, right = st.columns([5, 1])
        with left:
            if st.button(("● " if cid == st.session_state.chat_id else "") + title,
                         key=f"history_{cid}", disabled=cid == st.session_state.chat_id,
                         use_container_width=True):
                open_chat(cid)
                st.rerun()
        with right:
            if st.button("🗑", key=f"delete_{cid}", help="Delete this conversation"):
                st.session_state.confirm_delete = cid
    if st.session_state.get("confirm_delete"):
        st.warning("Delete this conversation? This cannot be undone.")
        a, b = st.columns(2)
        with a:
            if st.button("Delete", type="primary", use_container_width=True):
                delete_chat(st.session_state.confirm_delete)
                st.session_state.confirm_delete = None
                st.rerun()
        with b:
            if st.button("Cancel", use_container_width=True):
                st.session_state.confirm_delete = None
                st.rerun()


st.markdown("<div class='brand'><span>✦</span> AstraOps Assistant</div>", unsafe_allow_html=True)
st.markdown("<div class='action-title'>ASTRAOPS · JOB MONITORING & INCIDENTS</div>", unsafe_allow_html=True)
a, b, c = st.columns(3)
with a:
    if st.button("🔴 Failed jobs", key="action_failed", use_container_width=True):
        if st.session_state.pending:
            st.warning("Finish or cancel the current decision first.")
        else:
            start_action("failed")
with b:
    if st.button("⏳ Long-running", key="action_long", use_container_width=True):
        if st.session_state.pending:
            st.warning("Finish or cancel the current decision first.")
        else:
            start_action("long")
with c:
    if st.button("🛠️ Create incident", key="action_incident", use_container_width=True):
        if st.session_state.pending:
            st.warning("Finish or cancel the current decision first.")
        else:
            start_action("incident")

if not st.session_state.messages:
    st.markdown("""<div class='hero'><h2>How can I help with your jobs today?</h2>
    <p>Review failed jobs, check long-running runs, or create an incident.</p></div>""", unsafe_allow_html=True)
else:
    for index, message in enumerate(st.session_state.messages):
        render(message, index, index == len(st.session_state.messages) - 1)

prompt = st.chat_input("Message Incident Assistant…")
if prompt:
    text = prompt.strip()
    lower = text.lower()
    if st.session_state.pending in ("approval", "incident_question", "long_claude_question"):
        if lower in YES | NO:
            add("user", "text", text=text)
            st.session_state.queued = Command(resume="yes" if lower in YES else "no")
        else:
            add("assistant", "text", text="Please approve or cancel the pending incident request.")
    elif st.session_state.pending == "selection":
        add("user", "text", text=text)
        st.session_state.queued = Command(resume=text)
    else:
        if "long-running" in lower or "long running" in lower or "running longer" in lower:
            action = "long"
        elif "incident" in lower and any(x in lower for x in ("create", "raise", "open")):
            action = "incident"
        elif any(x in lower for x in ("fail", "error", "job", "git", "task")):
            action = "failed"
        else:
            action = None
        add("user", "text", text=text)
        if st.session_state.title == "New chat":
            st.session_state.title = text[:56]
            save_chat()
        if action:
            start_action(action, show_user=False)
        else:
            add("assistant", "text", text="Choose **Failed job details**, **Long-running jobs**, or **Create an incident** to begin.")
            st.rerun()

# Process actions outside chat-message containers, avoiding nested chat messages.
if st.session_state.get("queued") is not None:
    payload = st.session_state.queued
    st.session_state.queued = None
    if isinstance(payload, dict):
        st.session_state.selected = []
    execute(payload)
