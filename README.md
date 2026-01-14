**🚀 MLOps Mini Project – End-to-End Machine Learning Pipeline**
# 📌 Overview

This project implements a complete MLOps lifecycle for a machine learning model, from data ingestion to training, optimization, deployment, monitoring, and automated retraining.

The goal is to demonstrate best practices in MLOps using modern tools such as ZenML, MLflow, Optuna, Docker, FastAPI, and Streamlit.

# 🧠 Project Objectives

Build a reproducible ML pipeline

Track experiments and models with MLflow

Optimize hyperparameters using Optuna

Deploy a trained model via API

Monitor predictions for data drift

Trigger automatic retraining

Prepare the project for CI/CD

# 🏗️ Architecture
.
├── data/
│   ├── raw/
│   └── processed/
├── steps/
│   ├── ingest_data.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── optimize_model.py
├── pipelines/
│   ├── training_pipeline.py
│   ├── optuna_pipeline.py
│   └── retrain_pipeline.py
├── deployment/
│   ├── app.py              # FastAPI inference + monitoring + retrain
│   └── streamlit_app.py    # Streamlit UI
├── docker-compose.yml
├── requirements.txt
├── .gitlab-ci.yml
└── README.md

# 🧰 Tech Stack
Category	Tools
Pipeline orchestration	ZenML
Experiment tracking	MLflow
Hyperparameter tuning	Optuna
Model training	Scikit-learn
API deployment	FastAPI + Uvicorn
Monitoring	Custom drift detection
Visualization	Streamlit
Containerization	Docker & Docker Compose
CI/CD	GitHub / GitLab CI (optional)
# 🔁 ML Pipeline Stages
## 1️⃣ Data Ingestion

Load raw dataset

Validate schema and format

## 2️⃣ Model Training

Train a classification model

Log metrics and parameters with MLflow

## 3️⃣ Hyperparameter Optimization (Optuna)

Search best hyperparameters

Track trials as nested MLflow runs

## 4️⃣ Model Registration

Save the best model

Store artifacts in MLflow

## 5️⃣ Deployment (Inference API)

Serve the model via FastAPI

/predict endpoint

## 6️⃣ Monitoring

Track prediction statistics

Detect simple data drift

Store recent requests

## 7️⃣ Automated Retraining

Trigger retraining if drift exceeds threshold

Launch ZenML retrain pipeline

🚀 How to Run the Project Locally
# 🔧 1. Clone the repository
git clone https://github.com/<YOUR_USERNAME>/mlops-mini-project.git
cd mlops-mini-project

# 📦 2. Install dependencies
pip install -r requirements.txt

# ▶️ 3. Run MLflow
mlflow ui --port 5000


Open 👉 http://127.0.0.1:5000

# 🔁 4. Run Training Pipeline
python run_pipeline.py

# ⚙️ 5. Run Optimization (Optuna)
python run_optuna.py

# 🌐 6. Start the API
uvicorn deployment.app:app --reload --port 8000


API docs 👉 http://127.0.0.1:8000/docs

# 📊 7. Run Streamlit App
streamlit run deployment/streamlit_app.py

# 📡 API Endpoints
Endpoint	Method	Description
/	GET	Health check
/predict	POST	Model inference
/monitoring	GET	Drift metrics
/retrain	POST	Trigger retraining
🧪 Example Prediction Request
POST /predict
{
  "features": [5.1, 3.5, 1.4, 0.2]
}

# 🔄 CI/CD & CT

CI triggers on code changes

Retraining pipeline can be automated

Docker-ready for cloud deployment

# ☁️ Deployment Options

✅ Local (Docker)

☁️ AWS EC2 / Elastic Beanstalk

☁️ Azure App Service

☁️ GCP Cloud Run

# 📈 Future Improvements

Prometheus & Grafana monitoring

Advanced drift detection (EvidentlyAI)

Canary deployments

Feature store integration

# 👤 Author

Achraf SAKKA ROUIS
MLOps / Data Science Project
2026

# 📜 License

This project is for educational and academic purposes.
