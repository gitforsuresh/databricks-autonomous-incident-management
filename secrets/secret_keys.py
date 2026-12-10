from databricks.sdk import WorkspaceClient

# Initialize Databricks SDK
w = WorkspaceClient()

# GitHub credentials
github_app_id = w.dbutils.secrets.get(
    scope="github_details",
    key="username"
)

github_app_key = w.dbutils.secrets.get(
    scope="github_details",
    key="password"
)

# ServiceNow credentials
snow_app_id = w.dbutils.secrets.get(
    scope="snow_details",
    key="username"
)

snow_app_key = w.dbutils.secrets.get(
    scope="snow_details",
    key="password"
)