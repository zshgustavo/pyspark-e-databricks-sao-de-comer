# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - UDFs versus native functions
# MAGIC
# MAGIC Prefer built-in functions in `pyspark.sql.functions`. They run inside Spark's execution plan on the JVM. A Python UDF hops between the JVM and a Python process for every row, which is slower and can hide optimizations.
# MAGIC
# MAGIC If you truly need custom Python, a pandas UDF (vectorized, using Apache Arrow) is usually much faster than a row-at-a-time Python UDF. That still does not beat an equivalent native function.
# MAGIC
# MAGIC Official references:
# MAGIC - https://docs.databricks.com/aws/en/udf/pandas
# MAGIC - https://spark.apache.org/docs/latest/api/python/user_guide/udfandudtf.html

# COMMAND ----------

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import pandas_udf, udf
from pyspark.sql.types import StringType


def get_spark(app_name="pyspark-course-udfs"):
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

products_df = spark.createDataFrame(
    [
        (1, "laptop", "electronics"),
        (2, "keyboard", "electronics"),
        (3, "notebook set", "office"),
        (4, None, "office"),
    ],
    schema="product_id INT, product_name STRING, category STRING",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prefer the native function
# MAGIC
# MAGIC The next two columns do the same thing. Use `F.upper` (or `F.initcap`, `F.trim`, `F.when`, and so on) whenever the built-in exists.

# COMMAND ----------


@udf(returnType=StringType())
def to_upper_python(value):
    """Row-at-a-time Python UDF. Shown for contrast; do not use this when F.upper exists."""
    if value is None:
        return None
    return value.upper()


@pandas_udf("string")
def to_upper_pandas(values: pd.Series) -> pd.Series:
    """Vectorized pandas UDF. Better than a row-at-a-time UDF, still slower than F.upper here."""
    return values.str.upper()


compared_df = (
    products_df.withColumn("native_upper", F.upper(F.col("product_name")))
    .withColumn("python_udf_upper", to_upper_python(F.col("product_name")))
    .withColumn("pandas_udf_upper", to_upper_pandas(F.col("product_name")))
)
display_df(compared_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## When a UDF is reasonable
# MAGIC
# MAGIC Use a UDF when the logic cannot be expressed with built-in functions, SQL expressions, or existing higher-order functions. Keep the Python as simple as possible, declare a return type, and test it on a small DataFrame first.
# MAGIC
# MAGIC A more realistic native alternative for conditional logic is `F.when`, not a UDF:

# COMMAND ----------

labeled_df = products_df.withColumn(
    "department",
    F.when(F.col("category") == "electronics", "Hardware")
    .when(F.col("category") == "office", "Supplies")
    .otherwise("Other"),
)
display_df(labeled_df)

print("UDFs complete. Continue with 06_performance_and_partitioning.py")
