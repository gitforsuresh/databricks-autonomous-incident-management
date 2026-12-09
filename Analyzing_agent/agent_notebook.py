# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "langgraph",
#   "langgraph-prebuilt",
#   "langgraph-sdk",
#   "langgraph-checkpoint",
# ]
# ///
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict, NotRequired, Any
from pyspark.sql import functions as F




# COMMAND ----------

class DatabricksState(TypedDict):
    question: str

    data: NotRequired[list[dict[str, Any]]]
    answer: NotRequired[str]

    recommendation: NotRequired[str]
    human_approval: NotRequired[bool]

    incident_number: NotRequired[str]
    incident_status: NotRequired[str]

# COMMAND ----------

def get_failed_jobs(state: DatabricksState):

    error_df = (spark.read.table("job_error_details").filter(F.col("status") == "N"))
    jobs = [row.asDict()for row in error_df.collect()]
    return {"data": jobs} 

# COMMAND ----------

def get_job_details(state: DatabricksState):

    question = state["question"].lower()
    jobs = state["data"]

    if "github" in question or "git url" in question:

        answer = [
            {
                "git_url": job["git_url"],
                "git_branch": job["git_branch"]
            }
            for job in jobs
        ]

    elif "job name" in question and "task name" in question:

        answer = [
            {
                "job_name": job["job_name"],
                "task_key": job["task_key"]
            }
            for job in jobs
        ]

    elif "job name" in question:

        answer = [
            {"job_name": job["job_name"]}
            for job in jobs
        ]

    elif any(
        keyword in question
        for keyword in ["task name", "task names", "failed tasks"]
    ):

        answer = [
            {"task_key": job["task_key"]}
            for job in jobs
        ]

    elif "error" in question:

        answer = [
            {
                "error_message": job["error_message"],
                "error_trace": job["error_trace"]
            }
            for job in jobs
        ]

    else:
        answer = jobs

    return {"answer": str(answer)}

# COMMAND ----------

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

    return {
        "recommendation": "\n\n".join(recommendations)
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

def create_incident(state: DatabricksState):

    print("Simulating incident creation...")

    print("Incident Notes:")
    print(state["recommendation"])

    return {
        "incident_number": "DEMO-INC-001",
        "incident_status": "Created (Simulation)"
    }

# COMMAND ----------

def skip_incident(state: DatabricksState):

    return {
        "incident_status": "Skipped by user"
    }

# COMMAND ----------

# DBTITLE 1,Build workflow graph
def build_workflow():
    graph = StateGraph(DatabricksState)

    graph.add_node("get_failed_jobs", get_failed_jobs)

    graph.add_node("get_job_details", get_job_details)

    graph.add_node(
        "generate_recommendation",
        generate_recommendation
    )

    graph.add_node("human_approval", human_approval)

    graph.add_node("create_incident", create_incident)

    graph.add_node("skip_incident", skip_incident)

    graph.add_edge(START, "get_failed_jobs")

    graph.add_edge(
        "get_failed_jobs",
        "get_job_details"
    )

    graph.add_edge(
        "get_job_details",
        "generate_recommendation"
    )

    graph.add_edge(
        "generate_recommendation",
        "human_approval"
    )

    graph.add_conditional_edges(
        "human_approval",
        route_approval,
        {
            "create_incident": "create_incident",
            "skip_incident": "skip_incident"
        }
    )

    graph.add_edge("create_incident", END)

    graph.add_edge("skip_incident", END)

    memory = InMemorySaver()

    return graph.compile(
        checkpointer=memory
    )


workflow = build_workflow()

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


config = make_config("databricks_incident_002")

result = run_workflow(
    "Provide the git url for the failed jobs",
    config
)

# COMMAND ----------

result['answer']

# COMMAND ----------

# DBTITLE 1,Show approval request
def show_approval_request(res):

    if "__interrupt__" in res:

        approval_request = res["__interrupt__"][0].value

        print(approval_request["question"])

        print("\nRecommendations:")
        print(approval_request["recommendation"])


show_approval_request(result)

# COMMAND ----------

# DBTITLE 1,Resume workflow after human decision
def resume_workflow(decision, config):

    return workflow.invoke(
        Command(resume=decision),
        config=config
    )


decision = input(
    "Would you like to create an incident? (yes/no): "
).strip().lower()

if decision not in ("yes", "no"):
    print("Invalid response. Please enter yes or no.")

else:
    result = resume_workflow(decision, config)

    print("Incident Status:", result["incident_status"])

# COMMAND ----------

import requests
instance = "https://dev504296.service-now.com/"
user_name = "admin"
password = "GN9Eq$=0iVmm"
url = f"{instance}/api/now/table/sys_user_group"
response = requests.get(
    url,
    auth=(user_name, password),
    params={
        "sysparm_fields": "sys_id,name",
        "sysparm_limit": 100
    },
    timeout=30
)
response.raise_for_status()

groups = response.json()["result"]

for group in groups:
    print(group["name"], group["sys_id"])

#/api/now/table/incident

# COMMAND ----------

response