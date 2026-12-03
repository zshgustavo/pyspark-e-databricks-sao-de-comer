# Databricks notebook source
# MAGIC %md
# MAGIC # 09 - Testing DataFrame transformations
# MAGIC
# MAGIC Keep test data tiny and generated in code. Assert on the resulting DataFrame instead of printing it.
# MAGIC
# MAGIC PySpark ships `assertDataFrameEqual` and `assertSchemaEqual` in `pyspark.testing.utils` (Spark 3.5+). They compare contents and schemas and raise an error when a check fails.
# MAGIC
# MAGIC PySpark 4.x's `assertDataFrameEqual` currently imports `pyspark.pandas`, which requires pandas 2.x. This course pins `pandas>=2.0.0,<3.0.0` in `requirements.txt` for that reason.
# MAGIC
# MAGIC Official reference:
# MAGIC - https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.testing.assertDataFrameEqual.html

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.testing.utils import assertDataFrameEqual, assertSchemaEqual


def get_spark(app_name="pyspark-course-testing"):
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## A small transformation worth testing
# MAGIC
# MAGIC The function below is the unit under test: it keeps completed orders and computes `line_total`.

# COMMAND ----------


def completed_line_totals(orders_df):
    """Return completed orders with a line_total column."""
    return (
        orders_df.filter(F.col("status") == "completed")
        .withColumn("line_total", F.col("quantity") * F.col("unit_price"))
        .select("order_id", "product", "line_total")
    )


input_df = spark.createDataFrame(
    [
        (1, "Laptop", 1, 3200.0, "completed"),
        (2, "Keyboard", 2, 120.0, "completed"),
        (3, "Mouse", 1, 45.0, "canceled"),
        (4, "Monitor", 1, 890.0, "pending"),
    ],
    schema="order_id INT, product STRING, quantity INT, unit_price DOUBLE, status STRING",
)

result_df = completed_line_totals(input_df)

expected_df = spark.createDataFrame(
    [
        (1, "Laptop", 3200.0),
        (2, "Keyboard", 240.0),
    ],
    schema="order_id INT, product STRING, line_total DOUBLE",
)

# COMMAND ----------

assertSchemaEqual(result_df.schema, expected_df.schema)
assertDataFrameEqual(result_df, expected_df)

display_df(result_df.orderBy("order_id"))
print("All assertions passed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to test next
# MAGIC
# MAGIC - Joins: include a row that does not match, and assert that `left_anti` or a `left` join behaves as you expect.
# MAGIC - Nulls: confirm `na.fill` / `na.drop` results with an explicit expected DataFrame.
# MAGIC - Windows: assert ranks on a partition that includes a tie.
# MAGIC
# MAGIC Run this file with `python notebooks/09_testing.py` locally, or run all cells in Databricks. A failed assertion stops the notebook with a Python exception.

# COMMAND ----------

print("Testing complete. You have finished the course notebooks.")
