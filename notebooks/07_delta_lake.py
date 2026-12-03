# Databricks notebook source
# MAGIC %md
# MAGIC # 07 - Delta Lake
# MAGIC
# MAGIC Delta Lake is the default table format on Databricks. This notebook creates a table, merges updates, queries an older version with time travel, and compact files with `OPTIMIZE`.
# MAGIC
# MAGIC On Databricks, use a Unity Catalog name such as `workspace.default.pyspark_course_orders`. Locally, the same APIs write to a temporary directory after the session is configured with `delta-spark`.
# MAGIC
# MAGIC Official references:
# MAGIC - https://docs.databricks.com/aws/en/delta/tutorial
# MAGIC - https://docs.databricks.com/aws/en/delta/history
# MAGIC - https://docs.databricks.com/aws/en/tables/clustering
# MAGIC - https://docs.delta.io/latest/quick-start.html

# COMMAND ----------

import os
import tempfile
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta.tables import DeltaTable


def running_on_databricks():
    """Detect a Databricks runtime without touching any secrets."""
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        return True
    try:
        dbutils  # noqa: F821 — injected by Databricks
        return True
    except NameError:
        return False


def get_spark(app_name="pyspark-course-delta"):
    """Reuse the Databricks session, or build a local session with the Delta extensions."""
    try:
        return spark  # noqa: F821 — injected by Databricks
    except NameError:
        from delta import configure_spark_with_delta_pip

        builder = (
            SparkSession.builder.appName(app_name)
            .master("local[*]")
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config(
                "spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            )
        )
        return configure_spark_with_delta_pip(builder).getOrCreate()


def display_df(df, n=20):
    """Use Databricks display() when available; otherwise fall back to show()."""
    try:
        display(df)  # noqa: F821 — injected by Databricks
    except NameError:
        df.show(n, truncate=False)


spark = get_spark()
ON_DATABRICKS = running_on_databricks()
TABLE_NAME = "workspace.default.pyspark_course_orders"
LOCAL_TABLE_PATH = str(Path(tempfile.mkdtemp(prefix="pyspark-course-delta-")) / "orders")

print("Running on Databricks:" , ON_DATABRICKS)
if not ON_DATABRICKS:
    print("Local Delta path:", LOCAL_TABLE_PATH)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create (or replace) a Delta table
# MAGIC
# MAGIC On Databricks, `writeTo(...).createOrReplace()` creates a Unity Catalog table. Locally, `format("delta").save(path)` writes a Delta directory.

# COMMAND ----------

orders_df = spark.createDataFrame(
    [
        (1, 101, "Laptop", "completed", 3200.0),
        (2, 102, "Keyboard", "completed", 240.0),
        (3, 103, "Notebook set", "completed", 92.5),
        (4, 104, "Monitor", "pending", 890.0),
    ],
    schema="order_id INT, customer_id INT, product STRING, status STRING, amount DOUBLE",
)

if ON_DATABRICKS:
    orders_df.writeTo(TABLE_NAME).createOrReplace()
    delta_table = DeltaTable.forName(spark, TABLE_NAME)
    current_df = spark.read.table(TABLE_NAME)
else:
    orders_df.write.format("delta").mode("overwrite").save(LOCAL_TABLE_PATH)
    delta_table = DeltaTable.forPath(spark, LOCAL_TABLE_PATH)
    current_df = spark.read.format("delta").load(LOCAL_TABLE_PATH)

display_df(current_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Merge (upsert)
# MAGIC
# MAGIC `DeltaTable.merge` updates matching rows and inserts new ones, following the official Databricks tutorial pattern: `whenMatchedUpdateAll()` plus `whenNotMatchedInsertAll()`.

# COMMAND ----------

updates_df = spark.createDataFrame(
    [
        (4, 104, "Monitor", "completed", 890.0),  # existing order changes status
        (5, 105, "Mouse", "completed", 45.0),     # new order
    ],
    schema="order_id INT, customer_id INT, product STRING, status STRING, amount DOUBLE",
)

(
    delta_table.alias("orders")
    .merge(updates_df.alias("updates"), "orders.order_id = updates.order_id")
    .whenMatchedUpdateAll()
    .whenNotMatchedInsertAll()
    .execute()
)

if ON_DATABRICKS:
    display_df(spark.read.table(TABLE_NAME).orderBy("order_id"))
else:
    display_df(spark.read.format("delta").load(LOCAL_TABLE_PATH).orderBy("order_id"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## History and time travel
# MAGIC
# MAGIC Every write creates a new table version. `history()` (or `DESCRIBE HISTORY` in SQL) lists them. `option("versionAsOf", 0)` reads the snapshot from just after the first write, before the merge.
# MAGIC
# MAGIC Databricks documents that time travel is not a long-term backup. Unless you increased data and log retention, plan on using only recent versions (the documented default window is 7 days). See https://docs.databricks.com/aws/en/delta/history

# COMMAND ----------

display_df(delta_table.history())

if ON_DATABRICKS:
    version_zero_df = spark.read.option("versionAsOf", 0).table(TABLE_NAME)
else:
    version_zero_df = (
        spark.read.format("delta").option("versionAsOf", 0).load(LOCAL_TABLE_PATH)
    )

print("Version 0 (before the merge) has these rows:")
display_df(version_zero_df.orderBy("order_id"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optimize
# MAGIC
# MAGIC Frequent small writes create many tiny files. `optimize().executeCompaction()` (or `OPTIMIZE table` in SQL) rewrites them into larger files.
# MAGIC
# MAGIC On Databricks, if predictive optimization is enabled for the table, you may not need to run this yourself.

# COMMAND ----------

delta_table.optimize().executeCompaction()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Liquid clustering (Databricks)
# MAGIC
# MAGIC Databricks recommends liquid clustering for new Delta tables, instead of Hive-style partitioning and `ZORDER`. Clustering is not compatible with those older layout techniques. After you set clustering keys, run `OPTIMIZE ... FULL` to apply them to existing data.
# MAGIC
# MAGIC Official references:
# MAGIC - https://docs.databricks.com/aws/en/tables/clustering
# MAGIC - https://docs.databricks.com/aws/en/sql/language-manual/delta-optimize
# MAGIC
# MAGIC The statements below run only on Databricks, where Unity Catalog and liquid clustering are available.

# COMMAND ----------

if ON_DATABRICKS:
    spark.sql(f"ALTER TABLE {TABLE_NAME} CLUSTER BY (customer_id)")
    spark.sql(f"OPTIMIZE {TABLE_NAME} FULL")
    print("Liquid clustering enabled on", TABLE_NAME)
else:
    print("Skipping liquid clustering: this feature is demonstrated on Databricks.")

print("Delta Lake complete. Continue with 08_structured_streaming.py")
