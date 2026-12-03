# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Getting started with DataFrames
# MAGIC
# MAGIC Create a DataFrame from in-memory sample data, inspect its schema, and preview rows.
# MAGIC All rows are generated in this notebook; nothing is downloaded.
# MAGIC
# MAGIC Official references:
# MAGIC - https://docs.databricks.com/aws/en/pyspark/basics
# MAGIC - https://docs.databricks.com/aws/en/getting-started/dataframes
# MAGIC - https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.SparkSession.createDataFrame.html

# COMMAND ----------

from datetime import date

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)


def get_spark(app_name="pyspark-course-getting-started"):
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
# MAGIC ## Define a schema explicitly
# MAGIC
# MAGIC Passing a `StructType` (or a DDL string) is safer than letting Spark infer types from a tiny sample.

# COMMAND ----------

orders_schema = StructType(
    [
        StructField("order_id", IntegerType(), False),
        StructField("customer_name", StringType(), True),
        StructField("city", StringType(), True),
        StructField("product", StringType(), True),
        StructField("category", StringType(), True),
        StructField("quantity", IntegerType(), True),
        StructField("unit_price", DoubleType(), True),
        StructField("order_date", DateType(), True),
        StructField("status", StringType(), True),
    ]
)

orders_data = [
    (1, "Ada Lovelace", "London", "Laptop", "Electronics", 1, 3200.0, date(2026, 1, 5), "completed"),
    (2, "Alan Turing", "Manchester", "Keyboard", "Electronics", 2, 120.0, date(2026, 1, 6), "completed"),
    (3, "Grace Hopper", "New York", "Notebook set", "Office", 5, 18.5, date(2026, 1, 6), "completed"),
    (4, "Katherine Johnson", "White Sulphur Springs", "Monitor", "Electronics", 1, 890.0, date(2026, 1, 7), "pending"),
    (5, "Donald Knuth", "Milwaukee", "Notebook set", "Office", 3, 18.5, date(2026, 1, 8), "completed"),
    (6, "Ada Lovelace", "London", "Mouse", "Electronics", 1, 45.0, date(2026, 1, 8), "canceled"),
    (7, "Barbara Liskov", "Los Angeles", "Desk chair", "Office", 1, 410.0, date(2026, 1, 9), "completed"),
    (8, "Alan Turing", "Manchester", "Laptop", "Electronics", 1, 2990.0, date(2026, 1, 10), "completed"),
    (9, "Grace Hopper", "New York", "Pen set", "Office", 10, 4.0, date(2026, 1, 11), "pending"),
    (10, "Linus Torvalds", "Helsinki", "Keyboard", "Electronics", 1, 150.0, date(2026, 1, 11), "completed"),
    (11, "Katherine Johnson", "White Sulphur Springs", "Notebook set", "Office", 2, 18.5, date(2026, 1, 12), "completed"),
    (12, "Barbara Liskov", "Los Angeles", "Monitor", "Electronics", 2, 790.0, date(2026, 2, 1), "completed"),
]

orders_df = spark.createDataFrame(orders_data, schema=orders_schema)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inspect the DataFrame
# MAGIC
# MAGIC `printSchema()` and `dtypes` describe types. `count()` is an action. `display()` (Databricks) or `show()` previews rows.

# COMMAND ----------

print("Columns:", orders_df.columns)
print("Row count:", orders_df.count())
orders_df.printSchema()
display_df(orders_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## A compact preview with `select` and `limit`
# MAGIC
# MAGIC `limit` is a transformation. Combined with `display` / `show` it becomes an action that returns only a few rows.

# COMMAND ----------

preview_df = orders_df.select("order_id", "customer_name", "product", "quantity", "unit_price").limit(5)
display_df(preview_df)

# COMMAND ----------

# You can also create a DataFrame from a DDL string, which is equivalent for simple types.
ddl_df = spark.createDataFrame(
    [(1, "Ada"), (2, "Alan")],
    schema="id INT, name STRING",
)
display_df(ddl_df)

print("Getting started complete. Continue with 02_transformations.py")
