# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Joins and aggregations
# MAGIC
# MAGIC Combine DataFrames with `join` and summarize them with `groupBy` and `agg`.
# MAGIC
# MAGIC Official references:
# MAGIC - https://docs.databricks.com/aws/en/pyspark/basics
# MAGIC - https://docs.databricks.com/aws/en/pyspark/reference/classes/dataframe/groupBy

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType, DoubleType


def get_spark(app_name="pyspark-course-joins"):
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

customers_df = spark.createDataFrame(
    [
        (101, "Ada Lovelace", "London", "gold"),
        (102, "Alan Turing", "Manchester", "silver"),
        (103, "Grace Hopper", "New York", "gold"),
        (104, "Katherine Johnson", "White Sulphur Springs", "gold"),
        (105, "Linus Torvalds", "Helsinki", "bronze"),
    ],
    schema="customer_id INT, customer_name STRING, city STRING, loyalty_tier STRING",
)

orders_df = spark.createDataFrame(
    [
        (1, 101, "Laptop", 1, 3200.0, "completed"),
        (2, 102, "Keyboard", 2, 120.0, "completed"),
        (3, 103, "Notebook set", 5, 18.5, "completed"),
        (4, 104, "Monitor", 1, 890.0, "pending"),
        (5, 101, "Mouse", 1, 45.0, "canceled"),
        (6, 102, "Laptop", 1, 2990.0, "completed"),
        (7, 103, "Pen set", 10, 4.0, "pending"),
        (8, 106, "Keyboard", 1, 150.0, "completed"),  # customer 106 is not in customers_df
    ],
    schema="order_id INT, customer_id INT, product STRING, quantity INT, unit_price DOUBLE, status STRING",
)

orders_df = orders_df.withColumn("line_total", F.col("quantity") * F.col("unit_price"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Join types
# MAGIC
# MAGIC Common values of `how`: `inner`, `left` (or `left_outer`), `right`, `outer`, `left_semi`, and `left_anti`.
# MAGIC If both sides share the join column name, you can pass `on="customer_id"` and Spark keeps a single copy of that column.

# COMMAND ----------

inner_df = orders_df.join(customers_df, on="customer_id", how="inner")
print("Inner join row count:", inner_df.count())
display_df(inner_df.select("order_id", "customer_id", "customer_name", "product", "line_total", "loyalty_tier"))

left_df = orders_df.join(customers_df, on="customer_id", how="left")
print("Left join keeps orders without a matching customer:")
display_df(left_df.select("order_id", "customer_id", "customer_name", "product", "line_total"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Aggregations
# MAGIC
# MAGIC `groupBy(...).agg(...)` is the DataFrame equivalent of SQL `GROUP BY`. Import aggregation functions from `pyspark.sql.functions`.

# COMMAND ----------

revenue_by_tier_df = (
    inner_df.filter(F.col("status") == "completed")
    .groupBy("loyalty_tier")
    .agg(
        F.count("*").alias("completed_orders"),
        F.sum("line_total").alias("revenue"),
        F.avg("line_total").alias("avg_order_value"),
        F.max("line_total").alias("max_order_value"),
    )
    .orderBy(F.col("revenue").desc())
)
display_df(revenue_by_tier_df)

# COMMAND ----------

# Multiple grouping columns, plus a simple count shorthand.
orders_by_customer_status_df = (
    left_df.groupBy("customer_name", "status")
    .count()
    .orderBy("customer_name", "status")
)
display_df(orders_by_customer_status_df)

print("Joins and aggregations complete. Continue with 04_window_functions.py")
