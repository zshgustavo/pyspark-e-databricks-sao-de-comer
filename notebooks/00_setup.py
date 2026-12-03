# Databricks notebook source
# MAGIC %md
# MAGIC # 00 - Setup
# MAGIC
# MAGIC This notebook explains how the course runs on Databricks and on a local Spark session.
# MAGIC It does not require any cloud credentials.
# MAGIC
# MAGIC Official references:
# MAGIC - https://docs.databricks.com/aws/en/getting-started/free-edition
# MAGIC - https://docs.databricks.com/aws/en/pyspark/
# MAGIC - https://docs.databricks.com/aws/en/getting-started/dataframes

# COMMAND ----------

# MAGIC %md
# MAGIC ## The `spark` session
# MAGIC
# MAGIC On Databricks, a `SparkSession` named `spark` is already attached to your notebook. You do not call `SparkSession.builder` and you do not install PySpark.
# MAGIC
# MAGIC Locally, the helper below creates a session only when `spark` is missing.

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def get_spark(app_name="pyspark-course-setup"):
    """Reuse the Databricks session when present; otherwise start a local one."""
    try:
        return spark  # noqa: F821 — injected by Databricks
    except NameError:
        return (
            SparkSession.builder.appName(app_name)
            .master("local[*]")
            .getOrCreate()
        )


def display_df(df, n=20):
    """Use Databricks display() when available; otherwise fall back to show()."""
    try:
        display(df)  # noqa: F821 — injected by Databricks
    except NameError:
        df.show(n, truncate=False)


spark = get_spark()
print("Spark version:", spark.version)
print("Application name:", spark.sparkContext.appName)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Transformations versus actions
# MAGIC
# MAGIC Spark **transformations** (`select`, `filter`, `withColumn`, `join`, `groupBy`, ...) build a plan and return a new DataFrame. DataFrames are immutable: the original is not changed.
# MAGIC
# MAGIC Spark **actions** (`show`, `count`, `collect`, `write`, `display`, ...) trigger computation. Because evaluation is lazy, Spark can optimize the whole plan before it runs.
# MAGIC
# MAGIC Official Databricks guidance: in production pipelines, writing data is typically the only action that should be present. Extra actions such as `count()` or `show()` in the middle of a job can break optimization and add cost. They are still useful while you learn. See https://docs.databricks.com/aws/en/pyspark/

# COMMAND ----------

sample_df = spark.createDataFrame(
    [("Ada", 36), ("Alan", 41), ("Grace", 28)],
    schema="name STRING, score INT",
)

# This is a transformation: nothing is computed yet.
filtered_df = sample_df.filter(F.col("score") >= 30)

# This is an action: Spark now executes the plan.
print("Rows with score >= 30:", filtered_df.count())
display_df(filtered_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Databricks Free Edition and Unity Catalog
# MAGIC
# MAGIC Databricks Free Edition replaced Community Edition in 2025. Workspaces include serverless compute and Unity Catalog. The default catalog is typically `workspace`, with a `default` schema.
# MAGIC
# MAGIC When you write tables on Databricks, use three-level names:
# MAGIC
# MAGIC ```
# MAGIC workspace.default.orders
# MAGIC ```
# MAGIC
# MAGIC The later Delta Lake notebook uses this pattern on Databricks and a local path when you run on your machine.
# MAGIC
# MAGIC Official references:
# MAGIC - https://docs.databricks.com/aws/en/getting-started/free-edition
# MAGIC - https://docs.databricks.com/aws/en/getting-started/dataframes

# COMMAND ----------

print("Setup complete. Continue with 01_getting_started.py")
