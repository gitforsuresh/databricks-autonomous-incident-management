# Streamlit front end for the Autonomous Incident Management agent
# (Analyzing_agent/agent_notebook). It runs the same LangGraph workflow:
#   get_failed_jobs -> get_job_details -> generate_recommendation
#   -> human_approval (interrupt) -> create_incident / skip_incident
# with Streamlit widgets replacing the notebook's input() prompt.

import ast
import json
import os
import re
import time
import uuid
from typing import Any, NotRequired, TypedDict

import streamlit as st
from databricks.sdk import WorkspaceClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

TABLE = "workspace.default.job_error_details"
WAREHOUSE_ID = os.environ.get("DATABRICKS_WAREHOUSE_ID", "ee3f494974d1e899")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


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

    columns = [c.name for c in resp.manifest.schema.columns]

    def parse(value):
        if value is None:
            return None
        try:
            return json.loads(value)
        except ValueError:
            return value

    rows = []
    for row in resp.result.data_array:
        rows.append({col: parse(val) for col, val in zip(columns, row)})
    return rows


# ----- Agent state (same as the notebook) -----


class DatabricksState(TypedDict):
    question: str

    data: NotRequired[list[dict[str, Any]]]
    answer: NotRequired[str]

    recommendation: NotRequired[str]
    human_approval: NotRequired[bool]

    incident_number: NotRequired[str]
    incident_status: NotRequired[str]


# ----- Graph nodes (ported from agent_notebook) -----


def get_failed_jobs(state: DatabricksState):
    jobs = run_sql(f"SELECT * FROM {TABLE} WHERE status = 'N'")
    return {"data": jobs}


def get_job_details(state: DatabricksState):
    question = state["question"].lower()
    jobs = state["data"]

    if "github" in question or "git url" in question:
        answer = [
            {"git_url": job["git_url"], "git_branch": job["git_branch"]}
            for job in jobs
        ]

    elif "job name" in question and "task name" in question:
        answer = [
            {"job_name": job["job_name"], "task_key": job["task_key"]}
            for job in jobs
        ]

    elif "job name" in question:
        answer = [{"job_name": job["job_name"]} for job in jobs]

    elif any(keyword in question for keyword in ["task name", "task names", "failed tasks"]):
        answer = [{"task_key": job["task_key"]} for job in jobs]

    elif "error" in question:
        answer = [
            {
                "error_message": job["error_message"],
                "error_trace": job["error_trace"],
            }
            for job in jobs
        ]

    else:
        answer = jobs

    return {"answer": str(answer)}


def generate_recommendation(state: DatabricksState):
    jobs = state["data"]
    recommendations = []

    for job in jobs:
        error = job["error_message"]

        if "NameError" in error:
            suggestion = "Check whether the variable is defined."
        elif "SyntaxError" in error:
            suggestion = "Check Python syntax and missing colons."
        else:
            suggestion = "Review the error trace."

        recommendations.append(
            f"Job: {job['job_name']}\n"
            f"Error: {error}\n"
            f"Suggestion: {suggestion}"
        )

    return {"recommendation": "\n\n".join(recommendations)}


def human_approval(state: DatabricksState):
    decision = interrupt(
        {
            "question": "Would you like to create an incident?",
            "recommendation": state["recommendation"],
            "options": ["yes", "no"],
        }
    )
    return {"human_approval": str(decision).lower() == "yes"}


def route_approval(state: DatabricksState):
    if state["human_approval"]:
        return "create_incident"
    return "skip_incident"


def create_incident(state: DatabricksState):
    return {
        "incident_number": "DEMO-INC-001",
        "incident_status": "Created (Simulation)",
    }


def skip_incident(state: DatabricksState):
    return {"incident_status": "Skipped by user"}


def build_workflow():
    graph = StateGraph(DatabricksState)

    graph.add_node("get_failed_jobs", get_failed_jobs)
    graph.add_node("get_job_details", get_job_details)
    graph.add_node("generate_recommendation", generate_recommendation)
    graph.add_node("human_approval", human_approval)
    graph.add_node("create_incident", create_incident)
    graph.add_node("skip_incident", skip_incident)

    graph.add_edge(START, "get_failed_jobs")
    graph.add_edge("get_failed_jobs", "get_job_details")
    graph.add_edge("get_job_details", "generate_recommendation")
    graph.add_edge("generate_recommendation", "human_approval")

    graph.add_conditional_edges(
        "human_approval",
        route_approval,
        {
            "create_incident": "create_incident",
            "skip_incident": "skip_incident",
        },
    )

    graph.add_edge("create_incident", END)
    graph.add_edge("skip_incident", END)

    return graph.compile(checkpointer=InMemorySaver())


# ----- Streamlit UI -----

st.set_page_config(
    page_title="Autonomous Incident Management", page_icon="🛠️", layout="wide"
)

if "workflow" not in st.session_state:
    st.session_state.workflow = build_workflow()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"incident-{uuid.uuid4().hex[:10]}"
if "result" not in st.session_state:
    st.session_state.result = None


def graph_config() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


st.title("🛠️ Autonomous Incident Management")
st.caption(
    "Front end for the LangGraph agent in agent_notebook — analyzes failed Databricks "
    "jobs, recommends fixes, and asks for human approval before creating an incident."
)

with st.form("ask_form", border=True):
    question = st.text_input(
        "Ask about the failed jobs",
        key="question",
        placeholder="e.g. Provide the git url for the failed jobs",
    )
    st.caption(
        "Recognized keywords: 'github' / 'git url', 'job name', 'task name', 'error'. "
        "Anything else returns the full job details."
    )
    run_clicked = st.form_submit_button("Send ➤", type="primary", use_container_width=True)

if run_clicked:
    if not st.session_state.question.strip():
        st.warning("Please type a question first.")
    else:
        # Fresh thread per run so the graph starts from a clean state.
        st.session_state.thread_id = f"incident-{uuid.uuid4().hex[:10]}"
        with st.spinner("Fetching failed jobs and running the agent graph..."):
            try:
                st.session_state.result = st.session_state.workflow.invoke(
                    {"question": st.session_state.question}, config=graph_config()
                )
            except Exception as exc:  # noqa: BLE001 - surface any failure to the user
                st.error(f"Agent run failed: {exc}")

result = st.session_state.result

if result is None:
    st.info("Ask a question above and click **Send** to start the agent.")
    st.stop()

# --- Agent answer ---
st.subheader("🤖 Agent answer")
answer = result.get("answer")
parsed = None
if answer:
    try:
        parsed = ast.literal_eval(answer)
    except (ValueError, SyntaxError):
        parsed = None

if isinstance(parsed, list) and parsed and all(isinstance(item, dict) for item in parsed):
    st.dataframe(
        [{k: clean(v) for k, v in item.items()} for item in parsed],
        use_container_width=True,
        hide_index=True,
    )
elif answer:
    st.code(clean(answer))
else:
    st.write("_")

# --- Failed jobs overview ---
data = result.get("data") or []
st.subheader(f"❌ Failed jobs analyzed ({len(data)})")
if data:
    preview_columns = [
        c for c in ("job_name", "task_key", "error_message", "notebook_path", "git_branch")
        if c in data[0]
    ]
    st.dataframe(
        [{k: clean(job.get(k)) for k in preview_columns} for job in data],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No failed jobs found (status = 'N').")

# --- Human approval / final status ---
if "__interrupt__" in result:
    approval_request = result["__interrupt__"][0].value

    st.subheader("🧑‍⚖️ Human approval required")
    st.write(approval_request["question"])
    st.markdown("**Recommendations:**")
    st.code(clean(approval_request["recommendation"]), language=None)

    col_yes, col_no, _ = st.columns([1, 1, 2])
    yes_clicked = col_yes.button("✅ Yes, create the incident", type="primary")
    no_clicked = col_no.button("❌ No, skip")

    if yes_clicked or no_clicked:
        decision = "yes" if yes_clicked else "no"
        with st.spinner("Resuming the agent graph..."):
            try:
                st.session_state.result = st.session_state.workflow.invoke(
                    Command(resume=decision), config=graph_config()
                )
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed to resume the graph: {exc}")
elif result.get("incident_status"):
    if result.get("human_approval"):
        st.success(
            f"🎉 Incident **{result.get('incident_number')}** created — "
            f"status: {result['incident_status']}"
        )
    else:
        st.warning(f"Incident not created — {result['incident_status']}.")

# --- Raw graph state (like the notebook's `result` cell) ---
with st.expander("🔍 Raw graph state"):
    visible_state = {
        k: clean(v) for k, v in result.items() if not k.startswith("__")
    }
    st.json(visible_state, expanded=True)

st.sidebar.success(f"Thread: `{st.session_state.thread_id}`")
