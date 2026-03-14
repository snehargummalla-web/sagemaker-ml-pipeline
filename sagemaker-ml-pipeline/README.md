# ☁️ Automated ML Pipeline on AWS SageMaker

> End-to-end MLOps pipeline — data ingestion (S3) → feature engineering → automated SageMaker training → model deployment triggered on accuracy threshold. 18% lower inference cost via auto instance-type selection.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![AWS SageMaker](https://img.shields.io/badge/AWS-SageMaker-FF9900?style=flat&logo=amazonaws&logoColor=white)](https://aws.amazon.com/sagemaker/)
[![Apache Airflow](https://img.shields.io/badge/Airflow-2.8-017CEE?style=flat&logo=apacheairflow&logoColor=white)](https://airflow.apache.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat)](LICENSE)

---

## 🎯 What It Does

A fully automated MLOps pipeline that retrains and redeploys a fraud classification model whenever new data arrives in S3 — with zero manual intervention. Auto-selects the optimal SageMaker instance type per model size to minimize cost.

**Key results:**
- **18% lower inference cost** vs. fixed instance baseline (auto instance-type selection)
- Full pipeline runs end-to-end in **< 25 minutes** on default config
- Model deployed automatically when validation accuracy exceeds **threshold (default: 0.92)**
- Airflow DAG handles retry logic, alerts, and state management

---

## 🏗 Pipeline Architecture

```
S3 Bucket (raw data)
      │  Airflow DAG triggered on new file upload
      ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 1: Data Validation                               │
│  ├── Schema validation (Great Expectations)             │
│  ├── Null / duplicate checks                            │
│  └── Feature distribution drift detection              │
└──────────────────────┬──────────────────────────────────┘
                       │ Pass
                       ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 2: Feature Engineering (SageMaker Processing)    │
│  ├── StandardScaler on numerical features               │
│  ├── One-hot encoding for categoricals                  │
│  └── Train / val / test split (70/15/15)                │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 3: Model Training (SageMaker Training Job)       │
│  ├── XGBoost (SageMaker built-in)                       │
│  ├── Hyperparameter Tuning (Bayesian, 20 jobs)          │
│  └── Auto instance-type selection (ml.m5 vs ml.c5)     │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 4: Evaluation Gate                               │
│  ├── Accuracy ≥ 0.92?  → Deploy                        │
│  └── Accuracy < 0.92?  → Alert + hold current model    │
└──────────────────────┬──────────────────────────────────┘
                       │ Accuracy threshold met
                       ▼
┌─────────────────────────────────────────────────────────┐
│  STAGE 5: Deployment                                    │
│  ├── SageMaker Endpoint update (blue/green)             │
│  ├── Model Registry entry                               │
│  └── SNS notification                                   │
└─────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- AWS account with SageMaker + S3 access
- IAM role with `AmazonSageMakerFullAccess` and `AmazonS3FullAccess`
- Python 3.11+, Docker (for local Airflow)

```bash
# Clone
git clone https://github.com/sneha-gummalla/sagemaker-ml-pipeline.git
cd sagemaker-ml-pipeline

# Install dependencies
pip install -r requirements.txt

# Configure AWS credentials
aws configure

# Copy and edit config
cp config/pipeline_config.yaml.example config/pipeline_config.yaml
# → Set your S3_BUCKET, SAGEMAKER_ROLE_ARN, etc.

# Launch local Airflow
docker-compose up -d

# Trigger the pipeline manually
python src/trigger_pipeline.py --data-path s3://your-bucket/data/train.csv
```

---

## 📁 Project Structure

```
sagemaker-ml-pipeline/
├── src/
│   ├── dags/
│   │   └── ml_pipeline_dag.py         # Airflow DAG definition
│   ├── pipeline/
│   │   ├── data_validation.py         # Great Expectations checks
│   │   ├── feature_engineering.py     # SageMaker Processing script
│   │   ├── train.py                   # SageMaker Training script
│   │   ├── evaluate.py                # Accuracy gate evaluation
│   │   ├── deploy.py                  # SageMaker endpoint deploy
│   │   └── instance_selector.py      # Auto instance-type logic ⭐
│   ├── trigger_pipeline.py
│   └── notify.py                      # SNS alert helper
├── config/
│   └── pipeline_config.yaml.example
├── tests/
│   ├── test_data_validation.py
│   ├── test_feature_engineering.py
│   └── test_instance_selector.py
├── docker-compose.yml                 # Local Airflow setup
├── requirements.txt
└── README.md
```

---

## ⭐ Auto Instance-Type Selector

The **18% cost reduction** comes from `instance_selector.py`, which picks the optimal SageMaker training instance based on dataset size and model complexity — instead of always defaulting to the most powerful (and expensive) option:

| Dataset Size | Model Type | Selected Instance | Hourly Cost |
|---|---|---|---|
| < 1 GB | XGBoost | ml.m5.large | $0.115 |
| 1–10 GB | XGBoost | ml.m5.xlarge | $0.23 |
| > 10 GB | XGBoost | ml.m5.4xlarge | $0.92 |
| Any | Deep Learning | ml.p3.2xlarge | $3.825 |

Baseline always used `ml.m5.4xlarge` regardless of dataset size → 18% average savings across 30 runs.

---

## 🧪 Tests

```bash
pytest tests/ -v --cov=src
```

---

## 📄 License

MIT © Sneha Reddy Gummalla
