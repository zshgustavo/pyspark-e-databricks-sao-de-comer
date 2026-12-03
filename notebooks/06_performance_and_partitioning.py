# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - Performance, partitioning, cache, and broadcast joins
# MAGIC
# MAGIC Read the physical plan before you tune. Then apply only the changes that the plan justifies.
# MAGIC
# MAGIC Official references:
# MAGIC - https://spark.apache.org/docs/latest/sql-ref-syntax-qry-explain.html
# MAGIC - https://spark.apache.org/docs/latest/sql-performance-tuning.html
# MAGIC - https://docs.databricks.com/aws/en/optimizations/aqe
# MAGIC - https://docs.databricks.com/aws/en/pyspark/reference/classes/dataframe/hint
# MAGIC - https://docs.databricks.com/aws/en/compute/serverless/dataframe-cache

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def get_spark(app_name="pyspark-course-performance"):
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

orders_df = spark.createDataFrame(
    [
        (1, 101, "Electronics", 3200.0, "London"),
        (2, 102, "Electronics", 240.0, "Manchester"),
        (3, 103, "Office", 92.5, "New York"),
        (4, 104, "Electronics", 890.0, "White Sulphur Springs"),
        (5, 101, "Electronics", 45.0, "London"),
        (6, 102, "Electronics", 2990.0, "Manchester"),
        (7, 103, "Office", 40.0, "New York"),
        (8, 105, "Electronics", 150.0, "Helsinki"),
    ],
    schema="order_id INT, customer_id INT, category STRING, amount DOUBLE, city STRING",
)

customers_df = spark.createDataFrame(
    [
        (101, "Ada Lovelace", "gold"),
        (102, "Alan Turing", "silver"),
        (103, "Grace Hopper", "gold"),
        (104, "Katherine Johnson", "gold"),
        (105, "Linus Torvalds", "bronze"),
    ],
    schema="customer_id INT, customer_name STRING, loyalty_tier STRING",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Read the plan with `explain`
# MAGIC
# MAGIC `mode="formatted"` prints a compact physical plan plus node details (Spark 3+). Look for `BroadcastHashJoin` versus `SortMergeJoin`, and for unexpected `Exchange` (shuffle) steps.

# COMMAND ----------

joined_df = orders_df.join(customers_df, on="customer_id", how="inner")
joined_df.explain(mode="formatted")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Adaptive Query Execution
# MAGIC
# MAGIC AQE re-optimizes the plan at runtime from actual statistics. Databricks enables it by default. You can inspect the flag, but you usually should not turn it off.

# COMMAND ----------

print("spark.sql.adaptive.enabled =", spark.conf.get("spark.sql.adaptive.enabled"))
print(
    "spark.sql.autoBroadcastJoinThreshold =",
    spark.conf.get("spark.sql.autoBroadcastJoinThreshold"),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Broadcast joins
# MAGIC
# MAGIC When one side is small, broadcast it so executors do not shuffle the large side. Two equivalent APIs:
# MAGIC
# MAGIC - `F.broadcast(small_df)`
# MAGIC - `small_df.hint("broadcast")`
# MAGIC
# MAGIC Spark may also broadcast automatically when the planned size is under `spark.sql.autoBroadcastJoinThreshold` (10 MB by default). A hint still helps when statistics are missing or stale.

# COMMAND ----------

broadcast_join_df = orders_df.join(F.broadcast(customers_df), on="customer_id", how="inner")
hint_join_df = orders_df.join(customers_df.hint("broadcast"), on="customer_id", how="inner")
broadcast_join_df.explain(mode="formatted")
display_df(broadcast_join_df.select("order_id", "customer_name", "category", "amount"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Partitioning in memory and on disk
# MAGIC
# MAGIC - `repartition(n)` or `repartition("col")` runs a full shuffle and can increase or decrease the number of partitions.
# MAGIC - `coalesce(n)` only reduces the number of partitions and avoids a full shuffle.
# MAGIC - `DataFrameWriter.partitionBy("col")` writes Hive-style directories (`category=Office/...`). Use it for file layouts you will later prune with a filter on that column.
# MAGIC
# MAGIC On Databricks, for **new Delta tables**, liquid clustering is recommended instead of Hive-style partitioning and `ZORDER`. That is covered in the Delta Lake notebook.

# COMMAND ----------

print("Default partitions for this DataFrame:", orders_df.rdd.getNumPartitions())
repartitioned_df = orders_df.repartition(4, "category")
print("After repartition(4, 'category'):", repartitioned_df.rdd.getNumPartitions())
coalesced_df = repartitioned_df.coalesce(2)
print("After coalesce(2):", coalesced_df.rdd.getNumPartitions())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cache only reused expensive results
# MAGIC
# MAGIC On classic Spark, `cache()` is lazy until an action materializes the data. On Databricks serverless compute, `cache()` materializes a snapshot immediately. In both cases: cache expensive reused work, not a one-time table scan, and call `unpersist()` when you are finished.

# COMMAND ----------

revenue_df = (
    broadcast_join_df.groupBy("loyalty_tier")
    .agg(F.sum("amount").alias("revenue"), F.count("*").alias("orders"))
    .cache()
)

# Materialize the cache on classic Spark (also works as a simple action everywhere).
print("Cached rows:", revenue_df.count())
display_df(revenue_df)
revenue_df.unpersist()

print("Performance complete. Continue with 07_delta_lake.py")
