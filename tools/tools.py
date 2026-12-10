# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///




# COMMAND ----------

@tool
def create_servicenow_incident(
    short_description: str,
    description: str
) -> dict:
    """Create a ServiceNow incident and return its details."""

    instance = "https://dev504296.service-now.com"

    username = 'databricks_api'

    password = "7CKzHs+oME;NOJ4B!R3@?R[egZU6]*<b6<q*FCZrD}ajmIyMjHSw$iyMC"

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