"""Incident Assistant: a polished Streamlit chat for Databricks monitoring.

Requirements: streamlit, databricks-sdk, langgraph, langgraph-checkpoint-sqlite, requests.
Configuration: DATABRICKS_WAREHOUSE_ID, INCIDENT_TABLE, SNOW_INSTANCE,
SNOW_SCOPE, CHAT_DB_PATH (optional). ServiceNow secrets: username, password.
Local SQLite stores conversations and graph checkpoints. Use a persistent volume
for production, and do not share one SQLite file across multiple app instances.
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
import streamlit as st
from databricks.sdk import WorkspaceClient
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langgraph.checkpoint.sqlite import SqliteSaver

st.set_page_config(page_title="Incident Assistant", page_icon="✦", layout="wide", initial_sidebar_state="expanded")

TABLE = os.getenv("INCIDENT_TABLE", "workspace.default.job_error_details")
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID", "ee3f494974d1e899")
SNOW_INSTANCE = os.getenv("SNOW_INSTANCE", "https://dev504296.service-now.com").rstrip("/")
SNOW_SCOPE = os.getenv("SNOW_SCOPE", "snow_details")
DB_PATH = os.getenv("CHAT_DB_PATH", "/tmp/incident_assistant.sqlite3")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
YES = {"yes", "y", "yeah", "approve", "approved", "create", "ok"}
NO = {"no", "n", "skip", "cancel", "later", "none"}
ACTIONS = {
    "failed": "Would you like to know the failed job details?",
    "long": "Would you like to know the long-running jobs?",
    "incident": "Would you like to create a ServiceNow incident?",
}

st.markdown("""<style>
:root {--accent:#10a37f;--ink:#e8e8e8;--surface:#212121;--edge:#3b3b3b}
html,body,[class*="css"],.stApp {font-family:Inter,ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
.stApp {background:#171717;color:var(--ink)}
[data-testid="stSidebar"] {background:#202020;border-right:1px solid #303030}
[data-testid="stSidebar"] * {font-size:.93rem}
.block-container {max-width:1000px;padding-top:1.4rem;padding-bottom:6rem}
h1,h2,h3 {letter-spacing:-.035em}
h1 {font-weight:650;font-size:1.9rem!important}
[data-testid="stChatMessage"] {background:transparent;border:none;padding:.6rem .2rem}
[data-testid="stChatMessage"] p {line-height:1.65}
[data-testid="stChatInput"] {border-radius:22px;overflow:hidden}
[data-testid="stChatInput"] textarea {background:#2b2b2b!important;color:#f3f3f3!important}
.stButton>button {border-radius:13px;border:1px solid #454545;background:#292929;color:#f5f5f5;padding:.56rem .8rem;transition:all .15s}
.stButton>button:hover {border-color:#10a37f;color:#eafff8;background:#24352f}
.stButton>button[kind="primary"] {background:#0e8f70;border-color:#0e8f70;color:white}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:17px!important;border-color:#383838!important;background:#222222}
[data-testid="stExpander"] {border:1px solid #363636;border-radius:12px;background:#242424}
small,.stCaption {color:#a9a9a9!important}
.brand {font-size:1.06rem;font-weight:680;letter-spacing:-.03em;margin:0 0 1rem}
.brand b {display:inline-flex;align-items:center;justify-content:center;width:30px;height:30px;border-radius:11px;background:#10a37f;color:white;margin-right:9px}
.hero {text-align:center;margin:3.5rem auto 1.7rem}
.hero h2 {font-size:2rem;font-weight:620;margin:.4rem 0}
.hero p {color:#aaa;font-size:1.05rem}
.kicker {color:#10c99b;font-weight:650;font-size:.76rem;text-transform:uppercase;letter-spacing:.12em}
.jobtitle {font-size:1.08rem;font-weight:650;letter-spacing:-.01em}
.pill {display:inline-block;padding:.15rem .55rem;border-radius:999px;background:#3a2d26;color:#ffbd91;font-size:.76rem;font-weight:650}
.pill-long {background:#283545;color:#a7ceff}
.subtle {color:#b6b6b6;font-size:.88rem}
.rule {height:1px;background:#343434;margin:12px 0}
</style>""", unsafe_allow_html=True)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    return ANSI.sub("", str(value or ""))


def safe_link(value):
    parsed = urlparse(str(value or ""))
    return str(value) if parsed.scheme == "https" and parsed.netloc else ""


def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT, updated TEXT, messages TEXT, workflow_id TEXT)")
    cols = {row[1] for row in conn.execute("PRAGMA table_info(chats)")}
    if "workflow_id" not in cols:
        conn.execute("ALTER TABLE chats ADD COLUMN workflow_id TEXT")
    conn.commit()
    return conn


@st.cache_resource
def resources():
    conn = db()
    saver = SqliteSaver(conn)
    return conn, build_workflow(saver)


def save_chat():
    conn, _ = resources()
    conn.execute("INSERT INTO chats(id,title,updated,messages,workflow_id) VALUES(?,?,?,?,?) "
                 "ON CONFLICT(id) DO UPDATE SET title=excluded.title,updated=excluded.updated,messages=excluded.messages,workflow_id=excluded.workflow_id",
                 (st.session_state.chat_id, st.session_state.title, utcnow(),
                  json.dumps(st.session_state.messages, default=str), st.session_state.workflow_id))
    conn.commit()


def list_chats():
    conn, _ = resources()
    return conn.execute("SELECT id,title FROM chats ORDER BY updated DESC LIMIT 40").fetchall()


def new_chat():
    st.session_state.chat_id = uuid.uuid4().hex
    st.session_state.title = "New chat"
    st.session_state.messages = []
    st.session_state.pending = None
    st.session_state.selected = []
    st.session_state.queued = None
    st.session_state.workflow_id = st.session_state.chat_id
    save_chat()


def open_chat(cid):
    conn, _ = resources()
    row = conn.execute("SELECT title,messages,workflow_id FROM chats WHERE id=?", (cid,)).fetchone()
    if not row:
        return
    st.session_state.chat_id = cid
    st.session_state.title = row[0]
    st.session_state.messages = json.loads(row[1])
    st.session_state.selected = []
    st.session_state.queued = None
    st.session_state.workflow_id = row[2] or cid
    # Restore interrupted workflow from SQLite checkpoint, not from displayed messages.
    _, graph = resources()
    snapshot = graph.get_state({"configurable": {"thread_id": st.session_state.workflow_id}})
    pending = None
    for task in getattr(snapshot, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            if isinstance(intr.value, dict):
                pending = intr.value.get("type")
                break
    st.session_state.pending = pending


def run_sql(statement):
    client = WorkspaceClient()
    response = client.statement_execution.execute_statement(
        statement=statement, warehouse_id=WAREHOUSE_ID, wait_timeout="50s"
    )
    def status():
        val = response.status.state
        return val.value if hasattr(val, "value") else str(val)
    deadline = time.monotonic() + 240
    while status() in ("PENDING", "RUNNING") and time.monotonic() < deadline:
        time.sleep(2)
        response = client.statement_execution.get_statement(response.statement_id)
    if status() != "SUCCEEDED":
        err = getattr(response.status, "error", None)
        raise RuntimeError(f"Data query {status()}: {getattr(err, 'message', '')}")
    if not getattr(response, "manifest", None) or not response.manifest.schema:
        return []
    cols = [c.name for c in response.manifest.schema.columns]
    # Fetch all result chunks, not just the first page.
    data = []
    result = getattr(response, "result", None)
    if result:
        data.extend(result.data_array or [])
        next_idx = getattr(result, "next_chunk_index", None)
        while next_idx is not None:
            chunk = client.statement_execution.get_statement_result_chunk_n(
                statement_id=response.statement_id, chunk_index=next_idx
            )
            data.extend(chunk.data_array or [])
            next_idx = getattr(chunk, "next_chunk_index", None)
    return [dict(zip(cols, row)) for row in data]


def sql_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def failed_rows():
    return run_sql(f"SELECT * FROM {TABLE} WHERE status='N' AND run_status='FAILED' "
                   "AND task_key <> 'long_running' ORDER BY job_name, job_id, run_id")


def long_rows():
    return run_sql(f"SELECT * FROM {TABLE} WHERE status='N' AND run_status='LONG_RUNNING' "
                   "ORDER BY start_time")


def grouped_jobs(rows):
    grouped = {}
    for r in rows:
        jid = str(r.get("job_id") or "")
        if not jid:
            continue
        job = grouped.setdefault(jid, {
            "job_id": jid, "job_name": r.get("job_name") or f"Job {jid}",
            "git_url": r.get("git_url") or "", "git_branch": r.get("git_branch") or "",
            "job_url": r.get("job_url") or "", "failures": [], "run_ids": [],
        })
        run_id = str(r.get("job_run_id") or r.get("run_id") or "")
        if run_id and run_id not in job["run_ids"]:
            job["run_ids"].append(run_id)
        job["failures"].append({
            "run_id": run_id, "task_key": r.get("task_key") or "",
            "error_message": clean(r.get("error_message")),
            "error_trace": clean(r.get("error_trace")),
            "notebook_path": r.get("notebook_path") or "",
            "job_url": r.get("job_url") or "",
        })
        for field in ("git_url", "git_branch", "job_url"):
            if not job[field] and r.get(field):
                job[field] = r[field]
    return list(grouped.values())


def suggestion(error):
    e = clean(error)
    if "NameError" in e:
        return "Check that the variable is defined or imported before use."
    if "SyntaxError" in e:
        return "Inspect the failing line for a missing colon, bracket or quote."
    if "timeout" in e.lower() or "TIMED_OUT" in e:
        return "Inspect slow operations and the configured task timeout."
    return "Inspect the full stack trace and the failing source code."


def recommend(job):
    return "\n\n".join(
        f"Run: {f['run_id'] or '-'} | Task: {f['task_key'] or '-'}\n"
        f"Error: {f['error_message'][:1200] or '-'}\n"
        f"Suggested action: {suggestion(f['error_message'])}"
        for f in job["failures"]
    )


def snow_credentials():
    client = WorkspaceClient()
    username = client.dbutils.secrets.get(SNOW_SCOPE, "username")
    password = client.dbutils.secrets.get(SNOW_SCOPE, "password")
    if not username or not password:
        raise RuntimeError("ServiceNow credentials are unavailable")
    return username, password


def create_snow(job, notes):
    description = [
        f"Job: {job['job_name']} (ID: {job['job_id']})",
        f"Failed parent runs: {', '.join(job['run_ids'])}",
        f"Repository: {job['git_url'] or '-'}",
        f"Branch: {job['git_branch'] or '-'}",
        f"Run URL: {job['job_url'] or '-'}", "", "Failed tasks:",
    ]
    for f in job["failures"]:
        description.extend([
            f"Run: {f['run_id']} | Task: {f['task_key']}",
            f"Notebook: {f['notebook_path'] or '-'}",
            f"Error: {f['error_message'][:4000]}",
            f"Trace: {f['error_trace'][:4000]}", "",
        ])
    resp = requests.post(
        f"{SNOW_INSTANCE}/api/now/table/incident", auth=snow_credentials(),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        json={
            "short_description": f"Databricks job failed: {job['job_name']}"[:160],
            "description": "\n".join(description),
            "work_notes": "Rule-based troubleshooting recommendations:\n\n" + notes
                          + "\n\nPlease validate before implementing changes.",
            "impact": "3", "urgency": "3",
        }, timeout=30,
    )
    resp.raise_for_status()
    record = resp.json()["result"]
    return {"number": record["number"], "sys_id": record["sys_id"]}


class AgentState(TypedDict):
    action: str
    jobs: NotRequired[list[dict[str, Any]]]
    selected: NotRequired[list[str]]
    notes: NotRequired[dict[str, str]]
    approved: NotRequired[bool]
    created: NotRequired[dict[str, dict[str, str]]]
    errors: NotRequired[dict[str, str]]
    update_errors: NotRequired[list[str]]
    updated: NotRequired[list[str]]


def fetch_failed(state: AgentState):
    return {"jobs": grouped_jobs(failed_rows())}


def fetch_long(state: AgentState):
    return {"jobs": long_rows()}


def route_action(state: AgentState):
    return "fetch_long" if state["action"] == "long" else "fetch_failed"


def route_failed(state: AgentState):
    return "choose_jobs" if state["action"] == "incident" and state.get("jobs") else END


def choose_jobs(state: AgentState):
    decision = interrupt({"type": "job_selection", "jobs": state.get("jobs") or []})
    ids = {j["job_id"] for j in state["jobs"]}
    names = {j["job_name"].lower(): j["job_id"] for j in state["jobs"]}
    entries = decision if isinstance(decision, (list, tuple)) else str(decision or "").split(",")
    selected = []
    for entry in entries:
        entry = str(entry).strip()
        jid = entry if entry in ids else names.get(entry.lower())
        if jid and jid not in selected:
            selected.append(jid)
    return {"selected": selected}


def route_selection(state: AgentState):
    return "make_notes" if state.get("selected") else END


def make_notes(state: AgentState):
    selected = set(state.get("selected") or [])
    return {"notes": {j["job_id"]: recommend(j) for j in state["jobs"] if j["job_id"] in selected}}


def approve(state: AgentState):
    decision = interrupt({"type": "approval", "notes": state.get("notes") or {}})
    return {"approved": str(decision).strip().lower() in YES}


def route_approval(state: AgentState):
    return "create_incidents" if state.get("approved") else END


def create_incidents(state: AgentState):
    selected = set(state.get("selected") or [])
    created, errors = {}, {}
    for job in state.get("jobs") or []:
        jid = job["job_id"]
        if jid not in selected:
            continue
        try:
            created[jid] = create_snow(job, state.get("notes", {}).get(jid, ""))
        except Exception as exc:
            errors[jid] = str(exc)
    return {"created": created, "errors": errors}


def update_tracking(state: AgentState):
    updated, errors = [], []
    for jid, incident in (state.get("created") or {}).items():
        # Update only rows that were fetched for this job. This prevents
        # marking later failures processed if they arrived during approval.
        job = next(j for j in state["jobs"] if j["job_id"] == jid)
        run_ids = [int(x) for x in job["run_ids"] if str(x).isdigit()]
        if not run_ids:
            errors.append(f"Could not identify run IDs for {job['job_name']}")
            continue
        # job_run_id is the parent run ID in the ingestion notebook.
        sql = (
            f"UPDATE {TABLE} SET status='P', incident_no={sql_quote(incident['number'])}, "
            "actioned_at=current_timestamp() "
            f"WHERE job_id={int(jid)} AND job_run_id IN ({','.join(map(str, run_ids))}) "
            "AND status='N' AND run_status='FAILED' AND task_key <> 'long_running'"
        )
        try:
            run_sql(sql)
            updated.append(jid)
        except Exception as exc:
            errors.append(f"Tracking update failed for {job['job_name']}: {exc}")
    return {"updated": updated, "update_errors": errors}


def build_workflow(saver):
    graph = StateGraph(AgentState)
    for name, node in [
        ("fetch_failed", fetch_failed), ("fetch_long", fetch_long),
        ("choose_jobs", choose_jobs), ("make_notes", make_notes),
        ("approve", approve), ("create_incidents", create_incidents),
        ("update_tracking", update_tracking),
    ]:
        graph.add_node(name, node)
    graph.add_conditional_edges(START, route_action, {
        "fetch_failed": "fetch_failed", "fetch_long": "fetch_long",
    })
    graph.add_conditional_edges("fetch_failed", route_failed, {"choose_jobs": "choose_jobs", END: END})
    graph.add_edge("fetch_long", END)
    graph.add_conditional_edges("choose_jobs", route_selection, {"make_notes": "make_notes", END: END})
    graph.add_edge("make_notes", "approve")
    graph.add_conditional_edges("approve", route_approval, {"create_incidents": "create_incidents", END: END})
    graph.add_edge("create_incidents", "update_tracking")
    graph.add_edge("update_tracking", END)
    return graph.compile(checkpointer=saver)


def add_message(role, kind, **kwargs):
    st.session_state.messages.append({"role": role, "kind": kind, **kwargs})
    save_chat()


def run_graph(payload):
    _, graph = resources()
    config = {"configurable": {"thread_id": st.session_state.workflow_id}}
    interrupt_value = None
    with st.chat_message("assistant", avatar="✦"):
        with st.status("Looking into it…", expanded=True) as status:
            for chunk in graph.stream(payload, config=config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        interrupt_value = update[0].value
                        st.write("Ready for your input")
                    elif node == "fetch_failed":
                        st.write("Checked failed jobs")
                    elif node == "fetch_long":
                        st.write("Checked long-running jobs")
                    elif node == "make_notes":
                        st.write("Prepared troubleshooting suggestions")
                    elif node == "create_incidents":
                        st.write("Submitted incident requests")
                    elif node == "update_tracking":
                        st.write("Recorded incident outcomes")
            status.update(label="Ready" if interrupt_value else "Complete", state="complete", expanded=False)
    state = graph.get_state(config).values
    return interrupt_value, state


def process_result(inter, state):
    st.session_state.pending = None
    if inter and inter.get("type") == "job_selection":
        add_message("assistant", "selection", jobs=inter["jobs"],
                    text="Select the failed jobs you want to create incidents for. You can review each job before continuing.")
        st.session_state.pending = "job_selection"
    elif inter and inter.get("type") == "approval":
        add_message("assistant", "approval", notes=inter["notes"],
                    text="Review these troubleshooting suggestions. Create incidents for the selected jobs?")
        st.session_state.pending = "approval"
    elif state.get("created") is not None:
        add_message("assistant", "results", created=state.get("created") or {},
                    errors=state.get("errors") or {}, updates=state.get("update_errors") or [])
    elif state.get("action") == "long":
        add_message("assistant", "long", jobs=state.get("jobs") or [])
    elif state.get("action") == "failed":
        add_message("assistant", "failed", jobs=state.get("jobs") or [])
    elif state.get("action") == "incident" and not state.get("jobs"):
        add_message("assistant", "text", text="There are no pending failed jobs to create incidents for.")
    else:
        add_message("assistant", "text", text="Okay, no incidents were created. The selected jobs remain available for review.")
    save_chat()
    st.rerun()


def execute(payload):
    try:
        inter, state = run_graph(payload)
        process_result(inter, state)
    except Exception as exc:
        st.session_state.pending = None
        add_message("assistant", "error", text=f"I couldn't complete that request: {exc}")
        st.rerun()


def start_action(action):
    label = ACTIONS[action]
    add_message("user", "text", text=label)
    if st.session_state.title == "New chat":
        st.session_state.title = {"failed": "Failed job details", "long": "Long-running jobs", "incident": "Create ServiceNow incidents"}[action]
        save_chat()
    st.session_state.workflow_id = uuid.uuid4().hex
    st.session_state.queued = {"action": action}
    save_chat()


def job_copy_text(job):
    parts = [f"Job: {job['job_name']}", f"Job ID: {job['job_id']}",
             f"Failed parent runs: {', '.join(job['run_ids']) or '-'}",
             f"Git repository: {job['git_url'] or '-'}", f"Branch: {job['git_branch'] or '-'}",
             f"Run URL: {job['job_url'] or '-'}", ""]
    for f in job["failures"]:
        parts.extend([f"Run: {f['run_id']} | Task: {f['task_key']}",
                      f"Notebook: {f['notebook_path'] or '-'}", f"Error: {f['error_message']}",
                      f"Trace:\n{f['error_trace']}", ""])
    return "\n".join(parts)


def render_job(job, selectable=False, key_prefix=""):
    jid = job["job_id"]
    with st.container(border=True):
        a, b = st.columns([5, 1.4])
        with a:
            st.markdown(f"<div class='jobtitle'>{html.escape(job['job_name'])}</div>", unsafe_allow_html=True)
            st.caption(f"Job {jid}  ·  {len(job['run_ids'])} failed run(s)  ·  {len(job['failures'])} task failure(s)")
        with b:
            if selectable:
                selected = jid in st.session_state.selected
                if st.button("✓ Selected" if selected else "+ Select", key=f"{key_prefix}_{jid}",
                             type="primary" if selected else "secondary", use_container_width=True):
                    if selected:
                        st.session_state.selected.remove(jid)
                    else:
                        st.session_state.selected.append(jid)
                    st.rerun()
        meta = []
        if safe_link(job.get("job_url")):
            meta.append(f"[Open run]({job['job_url']})")
        if safe_link(job.get("git_url")):
            meta.append(f"[Repository]({job['git_url']})")
        if job.get("git_branch"):
            meta.append(f"Branch `{job['git_branch']}`")
        if meta:
            st.markdown(" · ".join(meta))
        for f in job["failures"][:3]:
            st.markdown(f"**{f['task_key'] or 'Task'}**  ·  {f['error_message'][:280] or 'No error message available'}")
        with st.expander("View full job details and error traces"):
            for f in job["failures"]:
                st.markdown(f"**Run {f['run_id'] or '-'} · {f['task_key'] or 'Task'}**")
                st.write(f['error_message'] or "No error message")
                if f['error_trace']:
                    st.code(f['error_trace'], language=None)
            st.caption("Copy the complete details below using the code block's copy control.")
            st.code(job_copy_text(job), language=None)


def render_long(row):
    name = row.get("job_name") or f"Job {row.get('job_id')}"
    start = row.get("start_time")
    duration = None
    try:
        duration = max(0, (time.time() * 1000 - int(start)) / 60000) if start else None
    except (ValueError, TypeError):
        pass
    with st.container(border=True):
        st.markdown(f"<div class='jobtitle'>{html.escape(name)}</div>", unsafe_allow_html=True)
        st.markdown("<span class='pill pill-long'>Long-running at last check</span>", unsafe_allow_html=True)
        st.caption(f"Job {row.get('job_id')}  ·  Run {row.get('run_id')}")
        if duration is not None:
            st.markdown(f"**Time since recorded start:** approximately {duration:.0f} minutes (run may have finished)")
        st.write(row.get("state_message") or "Exceeded the configured running-time threshold.")
        if safe_link(row.get("job_url")):
            st.markdown(f"[Open job run]({row['job_url']})")
        st.code(f"Job: {name}\nJob ID: {row.get('job_id')}\nRun: {row.get('run_id')}\n"
                f"Status at last ingestion: {row.get('run_status')}\n"
                f"Start time (epoch ms): {start}\nRun URL: {row.get('job_url') or '-'}", language=None)


def render_message(msg, index, last):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["text"])
        return
    with st.chat_message("assistant", avatar="✦"):
        kind = msg["kind"]
        if kind == "selection":
            st.markdown(msg["text"])
            for job in msg["jobs"]:
                render_job(job, selectable=last and st.session_state.pending == "job_selection", key_prefix=str(index))
            if last and st.session_state.pending == "job_selection":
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
            for jid, note in msg["notes"].items():
                with st.container(border=True):
                    st.markdown(f"**Job {jid} · Suggested next steps**")
                    st.code(note, language=None)
            st.caption("These suggestions are rule-based and should be validated before use.")
            if last and st.session_state.pending == "approval":
                a, b = st.columns([2, 1])
                with a:
                    if st.button("Approve and create incidents", type="primary", use_container_width=True):
                        st.session_state.queued = Command(resume="yes")
                with b:
                    if st.button("Cancel", use_container_width=True):
                        st.session_state.queued = Command(resume="no")
        elif kind == "failed":
            jobs = msg["jobs"]
            st.markdown(f"### Failed jobs\nFound **{len(jobs)}** job(s) awaiting review." if jobs else "No pending failed jobs found.")
            for job in jobs:
                render_job(job, key_prefix=str(index))
        elif kind == "long":
            jobs = msg["jobs"]
            st.markdown(f"### Long-running jobs\nFound **{len(jobs)}** record(s) at the last ingestion." if jobs else "No long-running records found at the last ingestion.")
            for row in jobs:
                render_long(row)
        elif kind == "results":
            created, errors = msg["created"], msg["errors"]
            st.markdown(f"### Incident results\n**{len(created)} created** · **{len(errors)} unsuccessful**")
            for jid, record in created.items():
                st.success(f"Job {jid}: incident {record['number']} created")
            for jid, error in errors.items():
                st.error(f"Job {jid}: {error}")
            for error in msg.get("updates", []):
                st.warning(error)
        elif kind == "error":
            st.error(msg["text"])
        else:
            st.markdown(msg.get("text", ""))


if "chat_id" not in st.session_state:
    new_chat()

with st.sidebar:
    st.markdown("<div class='brand'><b>✦</b> Incident Assistant</div>", unsafe_allow_html=True)
    if st.button("＋ New chat", use_container_width=True):
        new_chat()
        st.rerun()
    st.markdown("<div class='rule'></div>", unsafe_allow_html=True)
    st.caption("RECENT CHATS")
    for cid, title in list_chats():
        if st.button(("● " if cid == st.session_state.chat_id else "") + title,
                     key=f"chat_{cid}", use_container_width=True,
                     disabled=cid == st.session_state.chat_id):
            open_chat(cid)
            st.rerun()

st.markdown("<div class='brand'><b>✦</b> Incident Assistant</div>", unsafe_allow_html=True)
if not st.session_state.messages:
    st.markdown("""<div class='hero'><div class='kicker'>Your workspace companion</div>
    <h2>What can I help you with?</h2>
    <p>Review job failures, check long-running jobs, or create an incident.</p></div>""", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🔴  Failed job details", use_container_width=True):
            start_action("failed")
    with c2:
        if st.button("⏳  Long-running jobs", use_container_width=True):
            start_action("long")
    with c3:
        if st.button("🛠️  Create an incident", use_container_width=True):
            start_action("incident")
else:
    for i, message in enumerate(st.session_state.messages):
        render_message(message, i, i == len(st.session_state.messages) - 1)

prompt = st.chat_input("Message Incident Assistant…")
if prompt:
    text = prompt.strip()
    if st.session_state.pending == "approval":
        if text.lower() in YES | NO:
            add_message("user", "text", text=text)
            st.session_state.queued = Command(resume="yes" if text.lower() in YES else "no")
        else:
            add_message("assistant", "text", text="Please approve or cancel the incident request above.")
    elif st.session_state.pending == "job_selection":
        add_message("user", "text", text=text)
        st.session_state.queued = Command(resume=text)
    else:
        lower = text.lower()
        if any(x in lower for x in ("long-running", "long running", "running longer")):
            action = "long"
        elif "incident" in lower and any(x in lower for x in ("create", "raise", "open")):
            action = "incident"
        elif any(x in lower for x in ("fail", "error", "job", "git", "task")):
            action = "failed"
        elif lower in ("hi", "hello", "hey", "help", "menu"):
            action = None
        else:
            action = None
        add_message("user", "text", text=text)
        if st.session_state.title == "New chat":
            st.session_state.title = text[:56]
            save_chat()
        if action:
            st.session_state.workflow_id = uuid.uuid4().hex
            st.session_state.queued = {"action": action}
            save_chat()
        else:
            add_message("assistant", "text", text=(
                "Hello! Choose **Failed job details**, **Long-running jobs**, or "
                "**Create an incident** to get started."
            ))
            st.rerun()

if st.session_state.get("queued") is not None:
    payload = st.session_state.queued
    st.session_state.queued = None
    st.session_state.selected = [] if isinstance(payload, dict) else st.session_state.selected
    execute(payload)
