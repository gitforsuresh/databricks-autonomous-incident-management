import requests
from langchain_core.tools import tool
from secrets.secret_keys import snow_app_id,snow_app_key,github_app_key,github_app_id

@tool
def create_servicenow_incident(
    short_description: str,
    description: str,
    work_notes: str
) -> dict:
    """Create a ServiceNow incident and return its details."""

    instance = "https://dev504296.service-now.com"

    username = snow_app_id

    password = snow_app_key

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