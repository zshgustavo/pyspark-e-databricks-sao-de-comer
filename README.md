# PySpark for people who have never worked with Databricks

A hands-on course that takes you from your first DataFrame to Delta Lake and Structured Streaming, using the same PySpark APIs you will use at work, and following official Databricks conventions and best practices.

Repository: [github.com/zshgustavo/pyspark-e-databricks-sao-de-comer](https://github.com/zshgustavo/pyspark-e-databricks-sao-de-comer).

The examples are written as [Databricks source notebooks](https://docs.databricks.com/aws/en/notebooks/) (`.py` files that start with `# Databricks notebook source`). They also run locally with `pip install -r requirements.txt` and a local Apache Spark session.

## Who this is for

- People who know a little Python (and, ideally, some SQL) but have never opened a Databricks workspace.
- Data analysts, analytics engineers, and data engineers who want a progressive path instead of a reference dump.
- Anyone studying on [Databricks Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition) or on a laptop.

## What you will learn

You will learn how Spark actually evaluates work (lazy transformations versus actions), how to build reliable DataFrame pipelines, and how Databricks recommends you write, optimize, and store that work. The course stays on documented APIs from [PySpark on Databricks](https://docs.databricks.com/aws/en/pyspark/) and [Apache Spark](https://spark.apache.org/docs/latest/api/python/index.html). It does not invent helper functions or configuration keys.

## Prerequisites

- Comfortable writing basic Python (variables, functions, lists, and dictionaries).
- Helpful, but not required: `SELECT`, `WHERE`, `JOIN`, and `GROUP BY` in SQL.
- One of the two environments below.
- For local Spark: a JDK 17+ or 21 runtime, plus Python 3.10 or newer.

You do **not** need a paid Databricks workspace, a cluster you manage yourself, or cloud credentials. None of the notebooks contain secrets, tokens, or connection strings.

## How to run the examples

### Option A — Databricks Free Edition (recommended if you are new)

[Databricks Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition) replaced the legacy Community Edition, which was retired in 2025. Sign up, open a workspace, and use a Python notebook on serverless compute. The `spark` session is already available. You do not install PySpark or create a cluster.

Free Edition is a serverless, quota-limited environment. It does not support Scala or R. Outbound internet access from compute is restricted, which is why these notebooks generate sample data in code instead of downloading files.

**Import the notebooks**

1. **Git folder (best fit for this repo).** In the workspace, add a Git folder that points at this GitHub repository, then open any file under `notebooks/`. Databricks recognizes the `# Databricks notebook source` header and the `# COMMAND ----------` cell separators. Official guide: [Git and folders](https://docs.databricks.com/aws/en/repos/).
2. **Import a single file.** In the workspace, import a `.py` notebook. Official guide: [Manage notebooks](https://docs.databricks.com/aws/en/notebooks/notebooks-manage).
3. Run cells from top to bottom. On Databricks, use `display(df)` to preview results. The notebooks call a small `display_df()` helper so the same code falls back to `df.show()` when you run them locally.

On Databricks, prefer Unity Catalog three-level names (`catalog.schema.table`), for example `workspace.default.orders`. Free Edition workspaces have Unity Catalog enabled by default, with the `workspace` catalog and the `default` schema available to you.

### Option B — Local Apache Spark

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python notebooks/01_getting_started.py
```

You need a local JDK. The helpers at the top of each notebook create a `SparkSession` only when `spark` is not already defined.

Delta Lake examples use [`configure_spark_with_delta_pip`](https://docs.delta.io/latest/quick-start.html) from the `delta-spark` package when you are not on Databricks. Databricks already includes Delta Lake, so that configuration is unnecessary there.

## Course structure

Follow the notebooks in order. Each file is self-contained: it generates its own sample data and can be opened on its own in Databricks.

| Module | Notebook | Topics |
| --- | --- | --- |
| Setup | [`notebooks/00_setup.py`](notebooks/00_setup.py) | Workspace vs local Spark, `spark` and `display()`, transformations vs actions, Unity Catalog naming |
| DataFrames | [`notebooks/01_getting_started.py`](notebooks/01_getting_started.py) | Creating DataFrames, schemas, `printSchema`, `show` / `display` |
| Transformations | [`notebooks/02_transformations.py`](notebooks/02_transformations.py) | `select`, `filter` / `where`, `withColumn`, `cast`, null handling, sorts |
| Joins and aggregations | [`notebooks/03_joins_and_aggregations.py`](notebooks/03_joins_and_aggregations.py) | Join types, `groupBy` + `agg` |
| Window functions | [`notebooks/04_window_functions.py`](notebooks/04_window_functions.py) | `Window.partitionBy`, ranking, `lag` / `lead`, running totals |
| UDFs | [`notebooks/05_udfs.py`](notebooks/05_udfs.py) | Why native functions come first, Python UDFs, pandas UDFs |
| Performance and partitioning | [`notebooks/06_performance_and_partitioning.py`](notebooks/06_performance_and_partitioning.py) | `explain`, Adaptive Query Execution, `repartition` / `coalesce`, `partitionBy`, cache, broadcast joins |
| Delta Lake | [`notebooks/07_delta_lake.py`](notebooks/07_delta_lake.py) | Create, read, merge, time travel, `OPTIMIZE`, liquid clustering on Databricks |
| Structured Streaming | [`notebooks/08_structured_streaming.py`](notebooks/08_structured_streaming.py) | `readStream` / `writeStream`, triggers, a finite file-source example |
| Testing | [`notebooks/09_testing.py`](notebooks/09_testing.py) | Assertions on small DataFrames with `pyspark.testing` |

## Databricks best practices used in this course

These points are taken from official documentation, not from folklore:

- **DataFrames are immutable and lazily evaluated.** Transformations build a plan; actions (`show`, `count`, `write`, and so on) trigger work. In production pipelines, writing data is typically the only action that should be present. Intermediate actions can interrupt optimization. See [PySpark on Databricks](https://docs.databricks.com/aws/en/pyspark/).
- **Prefer built-in functions** in `pyspark.sql.functions` over Python UDFs. Native functions run in the JVM execution plan. If you truly need custom Python, a pandas UDF (Arrow + vectorized batches) is usually faster than a row-at-a-time Python UDF. See [pandas user-defined functions](https://docs.databricks.com/aws/en/udf/pandas) and the [PySpark UDF guide](https://spark.apache.org/docs/latest/api/python/user_guide/udfandudtf.html).
- **Cache with intent.** Cache the result of an expensive join or aggregation that you reuse in the same session, then call `unpersist()` when you are done. Do not cache a DataFrame you read only once. On classic Spark, `cache()` is lazy until an action materializes it. Serverless caching on Databricks materializes a snapshot when you call `cache()`. See [Caching data](https://spark.apache.org/docs/latest/sql-performance-tuning.html) and [Cache DataFrames on serverless compute](https://docs.databricks.com/aws/en/compute/serverless/dataframe-cache).
- **Broadcast the small side of a join** when one DataFrame is small enough to send to every executor (`broadcast()` or `hint("broadcast")`). Spark may also broadcast automatically when the planned size is under `spark.sql.autoBroadcastJoinThreshold` (10 MB by default). See [Performance Tuning](https://spark.apache.org/docs/latest/sql-performance-tuning.html) and [DataFrame.hint](https://docs.databricks.com/aws/en/pyspark/reference/classes/dataframe/hint).
- **Inspect plans with `explain`.** Use `df.explain(mode="formatted")` (or `EXPLAIN FORMATTED` in SQL) before you guess at a join strategy. See [EXPLAIN](https://spark.apache.org/docs/latest/sql-ref-syntax-qry-explain.html).
- **Adaptive Query Execution (AQE)** re-optimizes the plan at runtime from actual statistics. It is enabled by default on Databricks. See [Adaptive query execution](https://docs.databricks.com/aws/en/optimizations/aqe).
- **Be deliberate with sorts.** Sorting is expensive at scale, and order is not guaranteed after you write data and read it back. See [PySpark basics](https://docs.databricks.com/aws/en/pyspark/basics).
- **For new Delta Lake tables on Databricks, prefer liquid clustering** over Hive-style partitioning and `ZORDER`. Clustering is not compatible with partitioning or `ZORDER`. See [Use liquid clustering for tables](https://docs.databricks.com/aws/en/tables/clustering) and [OPTIMIZE](https://docs.databricks.com/aws/en/sql/language-manual/delta-optimize).
- **Time travel is not a long-term backup.** Databricks documents that you should use only the past 7 days for time travel unless you increased data and log retention. See [Work with table history](https://docs.databricks.com/aws/en/delta/history).
- **Do not call `collect()` or `toPandas()` on large DataFrames.** Those actions pull data to the driver.

## Official references

Databricks:

- [Sign up for Databricks Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition)
- [PySpark on Databricks](https://docs.databricks.com/aws/en/pyspark/)
- [PySpark basics](https://docs.databricks.com/aws/en/pyspark/basics)
- [Tutorial: Load and transform data using Apache Spark DataFrames](https://docs.databricks.com/aws/en/getting-started/dataframes)
- [Optimization recommendations on Databricks](https://docs.databricks.com/aws/en/optimizations/)
- [Tutorial: Create and manage Delta Lake tables](https://docs.databricks.com/aws/en/delta/tutorial)
- [Work with table history](https://docs.databricks.com/aws/en/delta/history)
- [pandas user-defined functions](https://docs.databricks.com/aws/en/udf/pandas)
- [Git folders](https://docs.databricks.com/aws/en/repos/)
- [Manage notebooks](https://docs.databricks.com/aws/en/notebooks/notebooks-manage)

Apache Spark and Delta Lake:

- [PySpark API reference](https://spark.apache.org/docs/latest/api/python/index.html)
- [Spark SQL Performance Tuning](https://spark.apache.org/docs/latest/sql-performance-tuning.html)
- [Structured Streaming Programming Guide](https://spark.apache.org/docs/latest/structured-streaming-programming-guide.html)
- [Getting started with Delta Lake](https://docs.delta.io/latest/quick-start.html)

## License

This course material is released under the [MIT License](LICENSE).
