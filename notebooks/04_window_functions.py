# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Window functions
# MAGIC
# MAGIC Window functions compute a value for each row using a related group of rows, without collapsing the DataFrame the way `groupBy` does.
# MAGIC
# MAGIC Official references:
# MAGIC - https://docs.databricks.com/aws/en/pyspark/reference/functions/rank
# MAGIC - https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/window.html

# COMMAND ----------

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


def get_spark(app_name="pyspark-course-windows"):
    """Reuse the Databricks session when present; otherwise start a local one."""
    try:
        return spark  # noqa: F821 — injected by Databricks
    except NameError:
        return (
            SparkSession.builder.appName(app_name)
            .master("local[*]")
            .getOrCreate()
        )


def display_df(df, n=30):
    """Use Databricks display() when available; otherwise fall back to show()."""
    try:
        display(df)  # noqa: F821 — injected by Databricks
    except NameError:
        df.show(n, truncate=False)


spark = get_spark()

sales_df = spark.createDataFrame(
    [
        ("Electronics", "Ada Lovelace", "2026-01-05", 3200.0),
        ("Electronics", "Alan Turing", "2026-01-06", 240.0),
        ("Office", "Grace Hopper", "2026-01-06", 92.5),
        ("Electronics", "Katherine Johnson", "2026-01-07", 890.0),
        ("Office", "Donald Knuth", "2026-01-08", 55.5),
        ("Electronics", "Ada Lovelace", "2026-01-08", 45.0),
        ("Office", "Barbara Liskov", "2026-01-09", 410.0),
        ("Electronics", "Alan Turing", "2026-01-10", 2990.0),
        ("Office", "Grace Hopper", "2026-01-11", 40.0),
        ("Electronics", "Linus Torvalds", "2026-01-11", 150.0),
    ],
    schema="category STRING, customer_name STRING, sale_date STRING, amount DOUBLE",
).withColumn("sale_date", F.to_date("sale_date"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ranking inside a partition
# MAGIC
# MAGIC `rank` leaves gaps after ties. `dense_rank` does not. `row_number` assigns a unique number even when the sort keys tie (the extra tie-break is not deterministic unless you add more `orderBy` columns).

# COMMAND ----------

category_amount_window = Window.partitionBy("category").orderBy(F.col("amount").desc())

ranked_df = (
    sales_df.withColumn("rank_in_category", F.rank().over(category_amount_window))
    .withColumn("dense_rank_in_category", F.dense_rank().over(category_amount_window))
    .withColumn("row_number_in_category", F.row_number().over(category_amount_window))
)
display_df(ranked_df.orderBy("category", F.col("amount").desc()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Offsets and running totals
# MAGIC
# MAGIC `lag` / `lead` look at neighboring rows. A running total uses `sum` over a frame from the start of the partition through the current row.

# COMMAND ----------

customer_time_window = Window.partitionBy("customer_name").orderBy("sale_date")

running_total_window = (
    Window.partitionBy("category")
    .orderBy("sale_date", "customer_name")
    .rowsBetween(Window.unboundedPreceding, Window.currentRow)
)

with_history_df = (
    sales_df.withColumn("previous_amount", F.lag("amount", 1).over(customer_time_window))
    .withColumn("next_amount", F.lead("amount", 1).over(customer_time_window))
    .withColumn("running_category_revenue", F.sum("amount").over(running_total_window))
)
display_df(with_history_df.orderBy("customer_name", "sale_date"))

print("Window functions complete. Continue with 05_udfs.py")
