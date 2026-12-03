# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Transformations
# MAGIC
# MAGIC Project, filter, add, and cast columns. Handle nulls. Sort only when you need a specific order.
# MAGIC
# MAGIC Official references:
# MAGIC - https://docs.databricks.com/aws/en/pyspark/basics
# MAGIC - https://docs.databricks.com/aws/en/pyspark/reference/classes/dataframe/select
# MAGIC - https://docs.databricks.com/aws/en/pyspark/reference/classes/dataframe/filter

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


def get_spark(app_name="pyspark-course-transformations"):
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
    (4, "Katherine Johnson", None, "Monitor", "Electronics", 1, 890.0, date(2026, 1, 7), "pending"),
    (5, "Donald Knuth", "Milwaukee", "Notebook set", "Office", 3, 18.5, date(2026, 1, 8), "completed"),
    (6, "Ada Lovelace", "London", "Mouse", "Electronics", 1, 45.0, date(2026, 1, 8), "canceled"),
    (7, "Barbara Liskov", "Los Angeles", "Desk chair", "Office", 1, 410.0, date(2026, 1, 9), "completed"),
    (8, "Alan Turing", "Manchester", "Laptop", "Electronics", 1, 2990.0, date(2026, 1, 10), "completed"),
    (9, "Grace Hopper", "New York", "Pen set", "Office", 10, 4.0, date(2026, 1, 11), "pending"),
    (10, "Linus Torvalds", "Helsinki", "Keyboard", "Electronics", None, 150.0, date(2026, 1, 11), "completed"),
]

orders_df = spark.createDataFrame(orders_data, schema=orders_schema)

# COMMAND ----------

# MAGIC %md
# MAGIC ## `select` and `withColumn`
# MAGIC
# MAGIC `select` projects columns. `withColumn` adds a column or replaces an existing column of the same name. Both return a new DataFrame.

# COMMAND ----------

with_total_df = orders_df.withColumn(
    "line_total",
    F.col("quantity") * F.col("unit_price"),
).withColumn(
    "category_upper",
    F.upper(F.col("category")),
)

selected_df = with_total_df.select(
    "order_id",
    "customer_name",
    "product",
    "quantity",
    "unit_price",
    "line_total",
    "category_upper",
    "status",
)
display_df(selected_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## `filter` / `where`
# MAGIC
# MAGIC `where` is an alias of `filter`. Combine boolean columns with `&` and `|`, and put each condition in parentheses.

# COMMAND ----------

completed_electronics_df = with_total_df.filter(
    (F.col("status") == "completed") & (F.col("category") == "Electronics")
)
display_df(completed_electronics_df.select("order_id", "customer_name", "product", "line_total", "status"))

# String expressions are also valid:
pending_df = with_total_df.where("status = 'pending'")
display_df(pending_df.select("order_id", "customer_name", "status"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Casts and types
# MAGIC
# MAGIC Use `cast` when a column arrives as a string or when you want a decimal type for money. Prefer an explicit schema at read time when you can.

# COMMAND ----------

casted_df = with_total_df.withColumn(
    "unit_price_cents",
    (F.col("unit_price") * F.lit(100)).cast("int"),
).withColumn(
    "order_date_as_string",
    F.col("order_date").cast("string"),
)
display_df(casted_df.select("order_id", "unit_price", "unit_price_cents", "order_date", "order_date_as_string"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Null handling
# MAGIC
# MAGIC `na.drop` and `na.fill` are the DataFrame methods documented in the Databricks PySpark basics guide.

# COMMAND ----------

print("Rows before drop:", orders_df.count())
dropped_any_nulls_df = orders_df.na.drop("any")
print("Rows after dropping any null:", dropped_any_nulls_df.count())

filled_df = orders_df.na.fill({"city": "Unknown"}).na.fill({"quantity": 0})
display_df(filled_df.select("order_id", "customer_name", "city", "quantity"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sorting
# MAGIC
# MAGIC Official Databricks guidance: sorting can be expensive at scale, and order is not guaranteed after you write the data and read it again. Use `orderBy` / `sort` when you need a specific order for a display or a top-N result.

# COMMAND ----------

top_completed_df = (
    with_total_df.filter(F.col("status") == "completed")
    .orderBy(F.col("line_total").desc_nulls_last())
    .limit(5)
)
display_df(top_completed_df.select("order_id", "customer_name", "product", "line_total"))

print("Transformations complete. Continue with 03_joins_and_aggregations.py")
