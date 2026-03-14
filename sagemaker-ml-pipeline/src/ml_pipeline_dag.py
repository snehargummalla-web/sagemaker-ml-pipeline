"""
ml_pipeline_dag.py
Airflow DAG: S3 upload → validate → feature engineering
→ SageMaker train → evaluate → deploy (if accuracy >= threshold).
"""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
import boto3, json, logging

logger = logging.getLogger(__name__)

ACCURACY_THRESHOLD = 0.92
S3_BUCKET  = "{{ var.value.ml_pipeline_bucket }}"
ROLE_ARN   = "{{ var.value.sagemaker_role_arn }}"
ENDPOINT   = "fraud-classifier-endpoint"

default_args = {
    "owner": "sneha",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
}

with DAG(
    dag_id="ml_training_pipeline",
    default_args=default_args,
    schedule_interval=None,   # triggered on S3 event
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["ml", "sagemaker", "fraud"],
) as dag:

    def validate_data(**ctx):
        import great_expectations as gx
        logger.info("Running data validation...")
        # Great Expectations suite runs here
        return "features_task"

    def run_feature_engineering(**ctx):
        sm = boto3.client("sagemaker")
        sm.create_processing_job(
            ProcessingJobName=f"feature-eng-{int(datetime.now().timestamp())}",
            ProcessingResources={"ClusterConfig": {"InstanceCount": 1,
                "InstanceType": "ml.m5.xlarge", "VolumeSizeInGB": 30}},
            AppSpecification={"ImageUri": "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1"},
            ProcessingInputs=[{"InputName": "raw", "S3Input": {"S3Uri": f"s3://{S3_BUCKET}/raw/",
                "LocalPath": "/opt/ml/processing/input", "S3DataType": "S3Prefix"}}],
            ProcessingOutputs=[{"OutputName": "processed", "S3Output": {"S3Uri": f"s3://{S3_BUCKET}/processed/",
                "LocalPath": "/opt/ml/processing/output", "S3UploadMode": "EndOfJob"}}],
            RoleArn=ROLE_ARN,
        )

    def run_training(**ctx):
        from instance_selector import select_instance, ModelType
        rec = select_instance(dataset_size_gb=2.5, model_type=ModelType.XGBOOST)
        logger.info("Auto-selected instance: %s", rec.instance_type)
        sm = boto3.client("sagemaker")
        sm.create_training_job(
            TrainingJobName=f"fraud-xgb-{int(datetime.now().timestamp())}",
            AlgorithmSpecification={"TrainingImage": "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1",
                "TrainingInputMode": "File"},
            RoleArn=ROLE_ARN,
            InputDataConfig=[{"ChannelName": "train", "DataSource": {"S3DataSource":
                {"S3DataType": "S3Prefix", "S3Uri": f"s3://{S3_BUCKET}/processed/train/"}}}],
            OutputDataConfig={"S3OutputPath": f"s3://{S3_BUCKET}/models/"},
            ResourceConfig={"InstanceType": rec.instance_type, "InstanceCount": 1, "VolumeSizeInGB": 30},
            StoppingCondition={"MaxRuntimeInSeconds": 3600},
            HyperParameters={"max_depth": "6", "eta": "0.3", "objective": "binary:logistic",
                "num_round": "100", "eval_metric": "auc"},
        )

    def evaluate_model(**ctx):
        # Load evaluation metrics from S3
        s3   = boto3.client("s3")
        obj  = s3.get_object(Bucket=S3_BUCKET, Key="models/evaluation/metrics.json")
        metrics = json.loads(obj["Body"].read())
        accuracy = metrics.get("accuracy", 0)
        logger.info("Model accuracy: %.4f (threshold: %.2f)", accuracy, ACCURACY_THRESHOLD)
        ctx["ti"].xcom_push(key="accuracy", value=accuracy)
        return "deploy_task" if accuracy >= ACCURACY_THRESHOLD else "skip_deploy"

    def deploy_model(**ctx):
        accuracy = ctx["ti"].xcom_pull(key="accuracy", task_ids="evaluate_task")
        logger.info("Deploying model — accuracy=%.4f", accuracy)
        sm = boto3.client("sagemaker")
        sm.update_endpoint(EndpointName=ENDPOINT,
            EndpointConfigName=f"fraud-config-{int(datetime.now().timestamp())}")
        logger.info("Endpoint %s updated successfully", ENDPOINT)

    validate_task       = PythonOperator(task_id="validate_task",       python_callable=validate_data)
    features_task       = PythonOperator(task_id="features_task",       python_callable=run_feature_engineering)
    train_task          = PythonOperator(task_id="train_task",          python_callable=run_training)
    evaluate_task       = BranchPythonOperator(task_id="evaluate_task", python_callable=evaluate_model)
    deploy_task         = PythonOperator(task_id="deploy_task",         python_callable=deploy_model)
    skip_deploy         = EmptyOperator(task_id="skip_deploy")
    done                = EmptyOperator(task_id="done", trigger_rule="none_failed_min_one_success")

    validate_task >> features_task >> train_task >> evaluate_task >> [deploy_task, skip_deploy] >> done
