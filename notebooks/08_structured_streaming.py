# Databricks notebook source
# MAGIC %md
# MAGIC # 08 - Structured Streaming
# MAGIC
# MAGIC Structured Streaming uses the same DataFrame API on an unbounded source. You describe the transformation once; Spark runs it as a stream.
# MAGIC
# MAGIC This example writes a few JSON files, then reads them with `readStream` and a finite `availableNow` trigger so the notebook can finish. That pattern is useful for tests and demos. Production jobs often use a processing-time trigger instead.
# MAGIC
# MAGIC Official reference:
# MAGIC - https://spark.apache.org/docs/latest/structured-streaming-programming-guide.html

# COMMAND ----------

import os
import tempfile
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType


def running_on_databricks():
    """Detect a Databricks runtime without touching any secrets."""
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        return True
    try:
        dbutils  # noqa: F821 — injected by Databricks
        return True
    except NameError:
        return False


def get_spark(app_name="pyspark-course-streaming"):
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

# On Databricks, a Unity Catalog volume is the preferred place for files, for example:
# /Volumes/workspace/default/<your-volume>/stream_input
# This notebook uses a session-local temporary directory so it also runs on a laptop.
base_dir = Path(tempfile.mkdtemp(prefix="pyspark-course-stream-"))
input_dir = base_dir / "input"
checkpoint_dir = base_dir / "checkpoint"
input_dir.mkdir(parents=True, exist_ok=True)
print("Input directory:", input_dir)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create a small file source
# MAGIC
# MAGIC Always declare the schema for a streaming file source. Schema inference on a stream is brittle because the first micro-batch may not represent later files.

# COMMAND ----------

events_schema = StructType(
    [
        StructField("event_id", IntegerType(), False),
        StructField("customer_name", StringType(), True),
        StructField("product", StringType(), True),
        StructField("amount", DoubleType(), True),
    ]
)

batch_one = spark.createDataFrame(
    [
        (1, "Ada Lovelace", "Laptop", 3200.0),
        (2, "Alan Turing", "Keyboard", 240.0),
    ],
    schema=events_schema,
)
batch_two = spark.createDataFrame(
    [
        (3, "Grace Hopper", "Notebook set", 92.5),
        (4, "Linus Torvalds", "Mouse", 45.0),
    ],
    schema=events_schema,
)

batch_one.write.mode("overwrite").json(str(input_dir))
batch_two.write.mode("append").json(str(input_dir))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Read, transform, and write the stream
# MAGIC
# MAGIC `trigger(availableNow=True)` processes all data that is currently available, then stops. Official programming guide: https://spark.apache.org/docs/latest/structured-streaming-programming-guide.html

# COMMAND ----------

events_stream_df = (
    spark.readStream.schema(events_schema)
    .json(str(input_dir))
    .withColumn("amount_with_tax", F.round(F.col("amount") * F.lit(1.1), 2))
    .withColumn("processed_at", F.current_timestamp())
)

query = (
    events_stream_df.writeStream.format("memory")
    .queryName("course_order_events")
    .outputMode("append")
    .option("checkpointLocation", str(checkpoint_dir))
    .trigger(availableNow=True)
    .start()
)
query.awaitTermination()

result_df = spark.sql("SELECT * FROM course_order_events ORDER BY event_id")
display_df(result_df)
print("Streaming query status:", query.status)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Notes for Databricks
# MAGIC
# MAGIC - Prefer a Unity Catalog volume for input files and checkpoints so every cluster node sees the same storage.
# MAGIC - For a continuous job, replace `availableNow` with a processing-time trigger such as `.trigger(processingTime="10 seconds")` and keep the query running.
# MAGIC - A Delta sink (`format("delta")`) is the usual production destination on Databricks, with a checkpoint location that you do not delete while the query is in use.

# COMMAND ----------

print("Structured Streaming complete. Continue with 09_testing.py")
