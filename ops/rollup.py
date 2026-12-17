from pyspark.sql import SparkSession,functions as f
spark=SparkSession.builder.appName('SeaGuard-minute-rollup').getOrCreate()
frames=spark.readStream.schema('mode string, ts long, vessels long, pairs long').json('/events')
summary=(frames.withColumn('event',f.timestamp_seconds('ts')).withWatermark('event','2 minutes')
  .groupBy('mode',f.window('event','1 minute'))
  .agg(f.max('pairs').alias('peak_pairs'),f.avg('vessels').alias('mean_vessels')))
(summary.writeStream.format('parquet').outputMode('append')
 .option('checkpointLocation','/rollup/checkpoints').start('/rollup/minutes').awaitTermination())
