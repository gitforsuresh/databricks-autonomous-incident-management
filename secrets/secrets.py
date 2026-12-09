# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
github_app_id = dbutils.secrets.get("myproject", "keys", "github_app_id")
github_app_key = dbutils.secrets.get("myproject", "keys","github_private_key")