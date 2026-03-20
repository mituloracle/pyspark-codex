import os
import time
from datetime import datetime

from pyspark.sql import SparkSession, functions as F, Window


def main():

    t0 = time.perf_counter()
    spark = (
        SparkSession.builder.appName("smart-meter-imputation")
        .config("spark.sql.shuffle.partitions", "200")
        .getOrCreate()
    )

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"output/run_{run_id}"
    os.makedirs(output_dir, exist_ok=True)

    # 1) Load generated input data
    df = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv("input/smart_meter_readings.csv")
        .withColumn("timestamp", F.to_timestamp("timestamp"))
    )

    # 2) Build previous/next reading context per meter
    w = Window.partitionBy("meter_id").orderBy("timestamp")
    df_ctx = (
        df.withColumn("prev_reading", F.lag("reading_kwh", 1).over(w))
        .withColumn("next_reading", F.lead("reading_kwh", 1).over(w))
        .withColumn("prev_ts", F.lag("timestamp", 1).over(w))
        .withColumn("next_ts", F.lead("timestamp", 1).over(w))
    )

    # 3) Weekly average (same meter + day-of-week + quarter-hour slot)
    df_slot = (
        df_ctx.withColumn("dow", F.dayofweek("timestamp"))
        .withColumn("qtr", F.expr("hour(timestamp) * 4 + floor(minute(timestamp)/15)"))
    )

    weekly_avg = (
        df_slot.filter(F.col("reading_kwh").isNotNull())
        .groupBy("meter_id", "dow", "qtr")
        .agg(F.avg("reading_kwh").alias("weekly_avg_kwh"))
    )

    df_joined = df_slot.join(weekly_avg, on=["meter_id", "dow", "qtr"], how="left")

    # 4) Imputation logic
    # If exactly one 15-min block between prev and next => average(prev,next)
    # Else fallback to weekly_avg_kwh
    single_block_gap = (
        (F.unix_timestamp("next_ts") - F.unix_timestamp("prev_ts")) == F.lit(1800)
    )

    imputed = (
        df_joined.withColumn(
            "imputed_kwh",
            F.when(
                F.col("reading_kwh").isNull() & single_block_gap & F.col("prev_reading").isNotNull() & F.col("next_reading").isNotNull(),
                (F.col("prev_reading") + F.col("next_reading")) / 2,
            ).when(
                F.col("reading_kwh").isNull(), F.col("weekly_avg_kwh")
            ).otherwise(F.col("reading_kwh")),
        )
        .withColumn("was_imputed", F.col("reading_kwh").isNull().cast("int"))
    )

    # 5) Persist output
    (
        imputed.select(
            "meter_id",
            "timestamp",
            "reading_kwh",
            "imputed_kwh",
            "was_imputed",
            "is_missing",
        )
        .coalesce(1)
        .write.mode("overwrite")
        .option("header", True)
        .csv(f"{output_dir}/imputed_meter_readings_csv")
    )
    print(f"Created: {output_dir}/imputed_meter_readings_csv")

    # 6) Quick quality summary
    summary = imputed.agg(
        F.count("*").alias("rows"),
        F.sum(F.col("reading_kwh").isNull().cast("int")).alias("null_before"),
        F.sum(F.col("imputed_kwh").isNull().cast("int")).alias("null_after"),
    )
    summary.show(truncate=False)

    # Save summary as a small CSV for the viewer
    summary_df = summary.toPandas()
    summary_df["run_id"] = run_id
    summary_df.to_csv(f"{output_dir}/run_summary.csv", index=False)
    print(f"Created: {output_dir}/run_summary.csv")

    # 7) Spark SQL equivalent timing (same result path via temp view)
    df_joined.createOrReplaceTempView("meter_ctx")
    sql_start = time.perf_counter()
    spark.sql(
        """
        SELECT
            meter_id,
            timestamp,
            reading_kwh,
            CASE
                WHEN reading_kwh IS NULL
                  AND (unix_timestamp(next_ts) - unix_timestamp(prev_ts)) = 1800
                  AND prev_reading IS NOT NULL
                  AND next_reading IS NOT NULL
                THEN (prev_reading + next_reading) / 2
                WHEN reading_kwh IS NULL THEN weekly_avg_kwh
                ELSE reading_kwh
            END AS imputed_kwh
        FROM meter_ctx
        """
    ).agg(
        F.count("*").alias("rows_sql"),
        F.sum(F.col("imputed_kwh").isNull().cast("int")).alias("null_after_sql"),
    ).show(truncate=False)
    sql_secs = time.perf_counter() - sql_start

    total_secs = time.perf_counter() - t0
    print(f"Spark SQL step time: {sql_secs:.2f} sec")
    print(f"Total PySpark pipeline time: {total_secs:.2f} sec")

    spark.stop()


if __name__ == "__main__":
    main()