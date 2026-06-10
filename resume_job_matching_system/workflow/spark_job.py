from __future__ import annotations

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, concat_ws, length, regexp_replace, trim


HDFS_ROOT = "/resume_matching"


def main() -> None:
    spark = (
        SparkSession.builder.appName("ResumeJobMatchingSparkClean")
        .master("local[*]")
        .getOrCreate()
    )

    resumes = spark.read.option("header", True).option("multiLine", True).csv(f"{HDFS_ROOT}/raw_data/resumes.csv")
    jobs = spark.read.option("header", True).option("multiLine", True).csv(f"{HDFS_ROOT}/raw_data/jobs.csv")

    clean_resumes = (
        resumes.dropDuplicates(["resume_id"])
        .fillna("")
        .withColumn("raw_text", trim(regexp_replace(col("raw_text"), "[；、，:：/]+", " ")))
        .withColumn("text_length", length(col("raw_text")))
        .withColumn("match_text", concat_ws(" ", col("education"), col("city"), col("raw_text")))
    )

    clean_jobs = (
        jobs.dropDuplicates(["job_id"])
        .fillna("")
        .withColumn("raw_text", trim(regexp_replace(col("raw_text"), "[；、，:：/]+", " ")))
        .withColumn("text_length", length(col("raw_text")))
        .withColumn("match_text", concat_ws(" ", col("education_req"), col("city"), col("raw_text")))
    )

    clean_resumes.write.mode("overwrite").option("header", True).csv(f"{HDFS_ROOT}/cleaned_data/resumes_spark")
    clean_jobs.write.mode("overwrite").option("header", True).csv(f"{HDFS_ROOT}/cleaned_data/jobs_spark")

    print("PySpark 清洗完成")
    print("输出目录：")
    print(f"{HDFS_ROOT}/cleaned_data/resumes_spark")
    print(f"{HDFS_ROOT}/cleaned_data/jobs_spark")
    spark.stop()


if __name__ == "__main__":
    main()

