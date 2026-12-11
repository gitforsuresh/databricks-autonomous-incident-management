# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "langgraph",
#   "langgraph-prebuilt",
#   "langgraph-sdk",
#   "langgraph-checkpoint",
#   "anthropic",
# ]
# ///
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict, NotRequired, Any
from pyspark.sql import functions as F
from pyspark.sql import Window
import re
from tools.snow_tools import create_servicenow_incident
from tools.github_tools import list_github_files,read_github_file,search_github_files,get_recent_commits,get_commit_details
from tools.claude_tools import analyze_with_claude
import uuid
github_tools = [
    list_github_files,
    read_github_file,
    search_github_files,
    get_recent_commits,
    get_commit_details
]

# COMMAND ----------

# DBTITLE 1,State definition
class DatabricksState(TypedDict):

    question: str

    data: NotRequired[list[dict[str, Any]]]

    answer: NotRequired[str]

    updated_job_ids: NotRequired[list[str]]

    analysis_errors: NotRequired[dict[str, str]]
    
    recommendation: NotRequired[str]

    recommendations: NotRequired[dict[str, str]]

    selected_jobs: NotRequired[list[dict[str, Any]]]

    wants_claude: NotRequired[bool]

    claude_recommendations: NotRequired[dict[str, str]]

    claude_status: NotRequired[str]

    analysis_source: NotRequired[str]

    wants_incident: NotRequired[bool]

    human_approval: NotRequired[bool]

    incident_number: NotRequired[str]

    incident_map: NotRequired[dict[str, str]]

    incident_sys_id_map: NotRequired[dict[str, str]]

    incident_errors: NotRequired[dict[str, str]]

    incident_status: NotRequired[str]

    table_updated: NotRequired[bool]

# COMMAND ----------

# DBTITLE 1,Welcome / login greeting node
MENU_OPTIONS = [
    "Would you like to know the failed job details?",
    "Would you like to know the long-running jobs?",
    "Would you like to create a ServiceNow incident?"
]

GREETINGS = ("", "hi", "hello", "hey", "start", "menu", "help")


def wants_job_listing(question: str) -> bool:
    """True when the user wants the failed-jobs listing (and afterwards gets
    asked which job names to raise incidents for)."""
    q = question.lower()
    if "job name" in q:
        return True
    if "list" in q and "job" in q:
        return True
    if "create" in q and "incident" in q:
        return True
    return False


def route_start(state: DatabricksState):

    question = (state.get("question") or "").lower().strip()

    if question in GREETINGS:
        return "welcome"

    if "long-running" in question or "long running" in question:
        return "get_long_running_jobs"

    return "get_failed_jobs"


def welcome(state: DatabricksState):
    """Greet the user when they log in and let them pick what to do next."""
    choice = interrupt({
        "question": (
            "Hi! I am your Databricks incident-management agent.\n"
            "I can help you find failed jobs, look up their details and "
            "create ServiceNow incidents.\nWhat would you like to do?"
        ),
        "options": MENU_OPTIONS,
    })
    return {"question": str(choice)}

# COMMAND ----------

def get_failed_jobs(state: DatabricksState):
    
    """One row per failed job: the most recent failure's full details,
    plus every distinct error_message gathered across that job's failed runs."""

    _ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

    error_df = (
    spark.read.table("job_error_details")
    .filter(
        (F.col("run_status") == "FAILED") &
        (F.col("status") == "N") &
        (F.col("task_key") != "long_running")
    ))


    # a job can fail repeatedly with different errors -> gather them per job_id
    per_job = error_df.groupBy("job_id").agg(
    F.collect_set("error_message").alias("error_messages"),
    F.collect_set("run_id").alias("run_ids"),
    F.countDistinct("run_id").alias("failed_run_count")
    )

    # row_number is deterministic here because the ordering is explicit:
    # the latest failed run (end_time, falling back to start_time) wins
    w = Window.partitionBy("job_id").orderBy(
        F.coalesce("end_time", "start_time").desc(), F.col("run_id").desc()
    )
    latest = (
        error_df.withColumn("rn", F.row_number().over(w))
        .filter(F.col("rn") == 1)
        .drop("rn")
        .join(per_job, "job_id")
    )

    jobs = []
    for row in latest.collect():
        d = row.asDict()
        d["error_messages"] = sorted(m for m in d["error_messages"] if m)
        d["error_message"] = _ANSI_RE.sub("", d.get("error_message") or "")
        d["error_trace"] = _ANSI_RE.sub("", d.get("error_trace") or "")
        jobs.append(d)
    if not jobs:
        return {
            "data": [],
            "answer": "No failed Databricks jobs found."
        }

    return {
    "data": jobs,
    "analysis_source": "failed"
    }

# COMMAND ----------

# DBTITLE 1,get_job_details (with job listing branch)
def get_job_details(state: DatabricksState):

    question = state["question"].lower()
    jobs = state["data"]

    if "failed job details" in question:

        answer = [
            {
                "job_name": job.get("job_name"),
                "task_key": job.get("task_key"),
                "job_url": job.get("job_url"),
                "error_message": job.get("error_message"),
                "error_trace": job.get("error_trace"),
                "git_url": job.get("git_url")
            }
            for job in jobs
        ]

    else:
        answer = jobs

    return {"answer": str(answer)}

def analysis_failed(state: DatabricksState):

    errors = state.get("analysis_errors", {})

    return {
        "incident_status": "Incident creation stopped because Claude analysis failed.",
        "recommendation": str(errors)
    }

# COMMAND ----------

def ask_incident(state: DatabricksState):
    """Ask whether the user wants to create an incident after viewing failed jobs."""

    decision = interrupt({
        "type": "incident_question",
        "question": "Would you like to create a ServiceNow incident?",
        "options": ["yes", "no"]
    })

    return {
        "wants_incident": str(decision).strip().lower() == "yes"
    }

# COMMAND ----------

def get_long_running_jobs(state: DatabricksState):

    long_running_df = (
        spark.read.table("job_error_details")
        .filter(
            (F.col("run_status") == "LONG_RUNNING") &
            (F.col("status") == "N")
        )
    )

    jobs = [
        row.asDict()
        for row in long_running_df.collect()
    ]

    return {
    "data": jobs,
    "answer": str(jobs) if jobs else "No long-running jobs found.",
    "analysis_source": "long_running"
    }

# COMMAND ----------

def ask_claude_recommendation(state: DatabricksState):
    """Ask whether the user wants Claude to analyze the retrieved jobs."""

    decision = interrupt({
        "type": "claude_recommendation",
        "question": (
            "Would you like Claude to analyze these jobs "
            "and provide root-cause findings and recommendations?"
        ),
        "options": ["yes", "no"]
    })

    return {
        "wants_claude": str(decision).strip().lower() == "yes"
    }

# COMMAND ----------

# DBTITLE 1,Job selection interrupt + routes
def select_jobs_for_incident(state: DatabricksState):
    """After listing the failed jobs, ask the user which job names to
    raise ServiceNow incidents for (comma-separated, or 'none')."""
    jobs = state["data"]
    job_names = sorted({job["job_name"] for job in jobs})

    selection = interrupt({
        "question": (
            "These are the failed jobs. For which job(s) should I create a "
            "ServiceNow incident? (comma-separated job names, or 'none')"
        ),
        "failed_jobs": job_names,
        "options": job_names + ["none"],
    })

    text = str(selection).strip()
    if not text or text.lower() in ("none", "no", "skip", "cancel", "exit"):
        return {"selected_jobs": []}

    picked = {name.strip().lower() for name in text.split(",") if name.strip()}
    selected = [job for job in jobs if job["job_name"].lower() in picked]
    return {"selected_jobs": selected}


def route_claude_decision(state: DatabricksState):

    if state.get("wants_claude"):
        return "analyze_with_claude"

    return "skip_claude"

def skip_claude(state: DatabricksState):

    return {
        "claude_status": "Claude analysis skipped by user"
    }

def route_after_claude(state: DatabricksState):

    if state.get("analysis_source") == "long_running":
        return END

    return "ask_incident"
    
def route_incident_question(state: DatabricksState):

    if state.get("wants_incident"):
        return "select_jobs_for_incident"

    return END

def route_after_recommendation(state: DatabricksState):

    if state.get("recommendations"):
        return "human_approval"

    return "analysis_failed"

def route_after_details(state: DatabricksState):

    question = state["question"].lower()

    # User directly requested incident creation
    if "create" in question and "incident" in question:
        return "select_jobs_for_incident"

    # User requested failed-job details
    if "failed job" in question or "failed jobs" in question:
        return "ask_incident"

    return END

def route_after_fetch(state: DatabricksState):

    if not state.get("data"):
        return END

    return "get_job_details"
    
def route_after_selection(state: DatabricksState):

    if state.get("selected_jobs"):
        return "generate_recommendation"

    return "skip_incident"

# COMMAND ----------

# DBTITLE 1,generate_recommendation (selected jobs)
def generate_recommendation(state: DatabricksState):
    """Analyze only user-selected failed jobs using Claude."""

    jobs = state.get("selected_jobs") or []

    recommendations = {}
    analysis_errors = {}

    for job in jobs:

        job_id = str(job["job_id"])

        try:
            result = analyze_with_claude(
                job=job,
                max_rounds=6,
                max_calls=12
            )

            analysis = result.get("analysis", "")

            if not result.get("complete") or not analysis.strip():
                raise RuntimeError(
                    "Claude did not complete the investigation."
                )

            recommendations[job_id] = analysis

        except Exception as exc:

            analysis_errors[job_id] = str(exc)

    combined = "\n\n".join(
        f"Job: {job_id}\n\n{analysis}"
        for job_id, analysis in recommendations.items()
    )
    if analysis_errors:

        combined += "\n\nClaude Analysis Failures:\n"

        for job_id, error in analysis_errors.items():

            combined += (
                f"\nJob ID: {job_id}\n"
                f"Error: {error}\n"
                "Incident creation will be skipped for this job.\n"
            )

    return {
        "recommendations": recommendations,
        "recommendation": combined,
        "analysis_errors": analysis_errors
    }

# COMMAND ----------

def human_approval(state: DatabricksState):

    decision = interrupt({
        "question": "Would you like to create an incident?",
        "recommendation": state["recommendation"],
        "options": ["yes", "no"]
    })

    return {
        "human_approval": str(decision).lower() == "yes"
    }

# COMMAND ----------

def route_approval(state: DatabricksState):

    if state["human_approval"]:
        return "create_incident"

    return "skip_incident"

# COMMAND ----------

# DBTITLE 1,create_incident_node (per selected job)
def create_incident_node(state: DatabricksState):

    jobs = state.get("selected_jobs")

    if jobs is None:
        jobs = state.get("data", [])

    recommendations = state.get("recommendations", {})
    analysis_errors = state.get("analysis_errors", {})

    created = []

    incident_map = {}
    incident_sys_id_map = {}
    incident_errors = {}

    for job in jobs:

        jid = str(job["job_id"])

        # NEW: Skip incident creation if Claude analysis failed
        if jid in analysis_errors:

            incident_errors[jid] = (
                "Claude analysis failed: "
                + analysis_errors[jid]
            )

            continue

        # NEW: Ensure Claude returned a recommendation
        recommendation = recommendations.get(jid, "")

        if not recommendation.strip():

            incident_errors[jid] = (
                "No Claude recommendation available."
            )

            continue

        try:

            result = create_servicenow_incident.invoke({

                "short_description": (
                    f"Databricks job failed: {job['job_name']}"
                ),

                "description": (
                    f"Job: {job['job_name']} (id {jid})\n"
                    f"Task: {job.get('task_key', '')}\n"
                    f"Job run URL: {job.get('job_url', '')}\n"
                    f"Git: {job.get('git_url', '')} "
                    f"(branch {job.get('git_branch', '')})\n\n"
                    f"Error messages:\n"
                    f"{chr(10).join(job.get('error_messages') or [])}\n\n"
                    f"Error trace:\n{job.get('error_trace', '')}"
                ),

                "work_notes": (
                    "Claude AI - Root Cause Analysis and Recommendations\n\n"
                    + recommendation
                    + "\n\nAI-generated findings. "
                      "Please validate before implementing changes."
                )

            })

            incident_map[jid] = result["number"]

            incident_sys_id_map[jid] = result["sys_id"]

            created.append(
                (job["job_name"], result["number"])
            )

        except Exception as exc:

            incident_errors[jid] = str(exc)

    return {

        "incident_number": ", ".join(
            number for _, number in created
        ),

        "incident_map": incident_map,

        "incident_sys_id_map": incident_sys_id_map,

        "incident_errors": incident_errors,

        "incident_status": (
            f"Created {len(created)} incident(s). "
            f"Failed: {len(incident_errors)}."
        )
    }

# COMMAND ----------

def skip_incident(state: DatabricksState):

    return {
        "incident_status": "Skipped by user"
    }

# COMMAND ----------

# DBTITLE 1,update_table node (status P/S + incident_no + actioned_at)
from delta.tables import DeltaTable

INCIDENTS_TABLE = "job_error_details"


def update_table_node(state: DatabricksState):
    """
    Update only the failed task runs retrieved for selected jobs.

    P = Incident created
    S = Incident skipped
    N = Pending
    """

    jobs = state.get("selected_jobs") or []

    if not jobs:
        return {
            "table_updated": False,
            "updated_job_ids": []
        }

    dt = DeltaTable.forName(spark, INCIDENTS_TABLE)

    incident_map = state.get("incident_map") or {}

    updated_job_ids = []

    for job in jobs:

        jid = str(job["job_id"])

        run_ids = [
            int(run_id)
            for run_id in (job.get("run_ids") or [])
            if run_id is not None
        ]

        if not run_ids:
            print(f"No run IDs available for job {jid}")
            continue

        condition = (
            (F.col("job_id") == int(jid))
            & (F.col("run_id").isin(run_ids))
            & (F.col("run_status") == "FAILED")
            & (F.col("status") == "N")
            & (F.col("task_key") != "long_running")
        )

        if state.get("human_approval"):

            incident_number = incident_map.get(jid)

            if not incident_number:
                print(
                    f"Job {jid}: Incident creation unsuccessful. "
                    "Keeping records pending."
                )
                continue

            dt.update(
                condition=condition,
                set={
                    "status": F.lit("P"),
                    "incident_no": F.lit(incident_number),
                    "actioned_at": F.current_timestamp()
                }
            )

            updated_job_ids.append(jid)

            print(
                f"Job {jid}: Runs {run_ids} processed. "
                f"Incident: {incident_number}"
            )

        else:

            dt.update(
                condition=condition,
                set={
                    "status": F.lit("S"),
                    "incident_no": F.lit("incident_skipped"),
                    "actioned_at": F.current_timestamp()
                }
            )

            updated_job_ids.append(jid)

            print(
                f"Job {jid}: Runs {run_ids} marked as skipped."
            )

    return {
        "table_updated": bool(updated_job_ids),
        "updated_job_ids": updated_job_ids
    }

# COMMAND ----------

# DBTITLE 1,Build workflow graph
def build_workflow():

    graph = StateGraph(DatabricksState)

    # Register nodes
    graph.add_node("welcome", welcome)
    graph.add_node("get_failed_jobs", get_failed_jobs)
    graph.add_node("get_job_details", get_job_details)
    graph.add_node("ask_incident", ask_incident)
    graph.add_node("analysis_failed",analysis_failed)
    graph.add_node("get_long_running_jobs", get_long_running_jobs)
    graph.add_node("select_jobs_for_incident", select_jobs_for_incident)
    graph.add_node("generate_recommendation", generate_recommendation)
    graph.add_node("human_approval", human_approval)
    graph.add_node("create_incident", create_incident_node)
    graph.add_node("skip_incident", skip_incident)
    graph.add_node("update_table", update_table_node)

    # START: Route based on user request
    graph.add_conditional_edges(
        START,
        route_start,
        {
            "welcome": "welcome",
            "get_failed_jobs": "get_failed_jobs",
            "get_long_running_jobs": "get_long_running_jobs"
        }
    )

    # Welcome menu: Route based on selected option
    graph.add_conditional_edges(
        "welcome",
        route_start,
        {
            "get_failed_jobs": "get_failed_jobs",
            "get_long_running_jobs": "get_long_running_jobs"
        }
    )

    # Failed jobs: Check whether jobs exist
    graph.add_conditional_edges(
        "get_failed_jobs",
        route_after_fetch,
        {
            "get_job_details": "get_job_details",
            END: END
        }
    )

    # Job details: Information request or incident creation
    graph.add_conditional_edges(
    "get_job_details",
    route_after_details,
    {
        "select_jobs_for_incident": "select_jobs_for_incident",
        "ask_incident": "ask_incident",
        END: END
    }
    )
    graph.add_conditional_edges(
    "ask_incident",
    route_incident_question,
    {
        "select_jobs_for_incident": "select_jobs_for_incident",
        END: END
    }
)

    # Long-running jobs: Display results and finish
    graph.add_edge(
        "get_long_running_jobs",
        END
    )

    # Job selection
    graph.add_conditional_edges(
        "select_jobs_for_incident",
        route_after_selection,
        {
            "generate_recommendation": "generate_recommendation",
            "skip_incident": "skip_incident"
        }
    )

    # Generate recommendations and request approval
    graph.add_conditional_edges(
    "generate_recommendation",
    route_after_recommendation,
    {
        "human_approval": "human_approval",
        "analysis_failed": "analysis_failed"
    })
        

    graph.add_edge("analysis_failed", END)

    # Human approval routing
    graph.add_conditional_edges(
        "human_approval",
        route_approval,
        {
            "create_incident": "create_incident",
            "skip_incident": "skip_incident"
        }
    )

    # Update tracking table
    graph.add_edge("create_incident", "update_table")
    graph.add_edge("skip_incident", "update_table")

    # Finish workflow
    graph.add_edge("update_table", END)

    memory = InMemorySaver()

    return graph.compile(checkpointer=memory)


workflow = build_workflow()
workflow

# COMMAND ----------

# DBTITLE 1,Run workflow
def make_config(thread_id):
    return {
        "configurable": {
            "thread_id": thread_id
        }
    }


def run_workflow(question, config):
    return workflow.invoke(
        {
            "question": question
        },
        config=config
    )


config = make_config(
    f"databricks_incident_{uuid.uuid4().hex}"
)

result = run_workflow(
    "hi",
    config
)

# COMMAND ----------

# DBTITLE 1,Answer display
result.get("answer", "(no answer yet - waiting for your input)")

# COMMAND ----------

# DBTITLE 1,Show interrupt / agent prompt
def show_interrupt(res):
    """Print whatever the agent is waiting on: the welcome menu, the job
    selection prompt, or the incident approval request."""
    if "__interrupt__" not in res:
        print("Nothing pending - the run finished.")
        return

    payload = res["__interrupt__"][0].value
    print(payload["question"])

    if "options" in payload:
        print("\nOptions:")
        for option in payload["options"]:
            print(f"  - {option}")
    if "failed_jobs" in payload:
        print("\nFailed jobs:", ", ".join(payload["failed_jobs"]))
    if "recommendation" in payload:
        print("\nRecommendations:\n" + payload["recommendation"])


show_interrupt(result)

# COMMAND ----------

# DBTITLE 1,Resume workflow after user input
def resume_workflow(decision, config):

    return workflow.invoke(
        Command(resume=decision),
        config=config
    )


decision = input("Your choice: ").strip()

result = resume_workflow(decision, config)

if "incident_status" in result:
    print("Incident Status:", result["incident_status"])
else:
    show_interrupt(result)