"""ServiceNow incident tool (Databricks Apps copy).

Differs from the repo-root version: credentials are resolved lazily at call
time (never at import) and the instance/scope come from SNOW_INSTANCE and
SNOW_SCOPE environment variables, so a missing or inaccessible secret scope
cannot stop the app from starting.
"""
import os

import requests
from databricks.sdk import WorkspaceClient
from langchain_core.tools import tool


@tool
def create_servicenow_incident(
    short_description: str,
    description: str,
    work_notes: str
) -> dict:
    """Create a ServiceNow incident and return its details."""

    scope = os.getenv("SNOW_SCOPE", "snow_details")
    instance = os.getenv("SNOW_INSTANCE",
                         "https://dev504296.service-now.com").rstrip("/")

    client = WorkspaceClient()
    username = client.dbutils.secrets.get(scope, "username")
    password = client.dbutils.secrets.get(scope, "password")

    if not username or not password:
        raise RuntimeError("ServiceNow credentials not available")

    response = requests.post(
        f"{instance}/api/now/table/incident",
        auth=(username, password),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json"
        },
        json={
            "short_description": short_description,
            "description": description,
            "work_notes":work_notes,
            "impact": "3",
            "urgency": "3"
        },
        timeout=30
    )

    response.raise_for_status()

    incident = response.json()["result"]

    return {
        "number": incident["number"],
        "sys_id": incident["sys_id"],
        "status": "created"
    }


