# OncoPredict AI: Breast Cancer Classification | ML Engineering Project

OncoPredict AI is an educational end-to-end machine learning web application designed to predict whether a breast tumor is **Benign** or **Malignant** using the **Breast Cancer Wisconsin Diagnostic Dataset**. 

This system implements clean architecture patterns, modular pipeline configurations, strict schema validation, database query tracking, automated evaluations, and visual frontend dashboards.

---

## 1. Machine Learning Pipeline Workflow
```mermaid
graph TD
    A[load_breast_cancer Scikit-Learn] -->|Ingestion| B(artifacts/data_ingestion/raw.csv)
    B -->|Validation Check| C{Schema validation against config/schema.yaml}
    C -->|Pass| D[artifacts/data_transformation/scaler.pkl & train/test.npy]
    C -->|Fail| E[Raise CustomException & Halt]
    D -->|Training| F[artifacts/model_trainer/model.pkl]
    F -->|Testing & Metrics| G[artifacts/model_evaluation/evaluation_report.json]
    G -->|Acceptance Accuracy >= 92%| H[Prototype inference eligibility]
```

---

## 2. System Architecture Diagram
```mermaid
graph LR
    User[Browser client] -->|HTML/JSON| FastAPI[FastAPI Backend Application]
    FastAPI -->|Check Parameters| Pydantic[Pydantic Input Validation]
    Pydantic -->|Valid Data| PredictPipeline[Prediction Pipeline]
    PredictPipeline -->|Standardize| Scaler[scaler.pkl]
    PredictPipeline -->|Inference| Model[model.pkl]
    FastAPI -->|Record Logs| SQLite[SQLite Audit History DB]
    FastAPI -->|Render Templates| Jinja[Jinja2 HTML Templates]
```

---

## 3. Sequence Diagram (Prediction Process)
```mermaid
sequenceDiagram
    autonumber
    actor User as Demo user
    participant App as FastAPI Server
    participant Pipe as Prediction Pipeline
    participant DB as SQLite DB
    
    User->>App: Submits clinical features form
    App->>App: Validates features with Pydantic Schema
    alt Validation Fails
        App-->>User: Re-renders form highlighting errors
    else Validation Passes
        App->>Pipe: Sends aligned feature values
        Pipe->>Pipe: Scales features and scores with model
        Pipe-->>App: Returns (Prediction, Probability)
        App->>DB: Logs inputs, outputs, and timestamp
        DB-->>App: Confirms row write
        App-->>User: Renders result page with gauge and medical disclaimer
    end
```

---

## 4. Directory Structure Explanation
```text
breast-cancer-prediction/
├── .github/workflows/         # CI/CD pipelines configuration
│   └── main.yml               # Automated PyTest & Docker builds
├── app/                       # FastAPI web service layer
│   ├── main.py                # Server entrypoint and controllers
│   └── schemas.py             # Pydantic data schemas
├── config/                    # Configurations folder
│   ├── config.yaml            # Paths and hyperparameter yaml
│   └── schema.yaml            # Wisconsin dataset features schema
├── src/                       # Core ML and utility modules
│   ├── components/            # Pipeline steps (Ingestion, Validation, etc.)
│   ├── config/                # Configurations manager
│   ├── constants/             # Global project constants
│   ├── entity/                # Data Transfer Objects (Dataclasses)
│   ├── exception/             # Centralized CustomException handling
│   ├── logger/                # Centralized file and stream logger
│   ├── pipeline/              # Training & Prediction execution flows
│   └── utils/                 # File helpers and SQLite Database Helper
├── static/                    # Front-end static assets
│   └── css/style.css          # Clinical theme stylesheet and animations
├── templates/                 # Jinja2 HTML templates
├── tests/                     # Unit and integration test suite
│   └── test_api.py            # API endpoint and schema tests
├── Dockerfile                 # Multi-stage production container setup
├── setup.py                   # Packaging layout metadata
├── requirements.txt           # Pinned python dependencies
└── verify_setup.py            # Phase verification scripts
```

---

## 5. Deployment Guide

### Local Development Setup
1. **Clone the repository and enter the directory**:
   ```bash
   git clone https://github.com/Shisank93/breast-cancer-prediction.git
   cd breast-cancer-prediction
   ```
2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```
4. **Run the training pipeline**:
   ```bash
   python verify_pipeline_phase3.py
   ```
5. **Start the FastAPI application**:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
   Open your browser to `http://127.0.0.1:8000`.

### Docker Deployment
The Dockerfile packages the prototype for reproducible local execution. It copies variables, builds dependencies, and runs model training inside the container environment.

1. **Build the Docker Image**:
   ```bash
   docker build -t breast-cancer-classifier:latest .
   ```
2. **Run the Container**:
   ```bash
   docker run -d -p 8000:8000 --name oncopredict-service breast-cancer-classifier:latest
   ```
3. **Verify running state**:
   ```bash
   curl http://127.0.0.1:8000/health
   ```

---

## 6. API Documentation

### Health Check Endpoint
* **URL**: `/health`
* **Method**: `GET`
* **Response**:
  ```json
  {
    "status": "healthy",
    "model_loaded": true,
    "scaler_loaded": true,
    "database_connection": "connected"
  }
  ```

### Run Prediction (HTML form)
* **URL**: `/predict`
* **Method**: `POST`
* **Payload Type**: Form data
* **Parameters**: 30 numeric fields (e.g. `mean_radius`, `worst_perimeter`, etc.).

---

## 7. Model Performance Metrics
The evaluation pipeline reports accuracy, malignant-class precision, recall, F1, ROC-AUC and a confusion matrix. Regenerate the report using `python verify_pipeline_phase3.py`; previous benign-class metrics are not directly comparable. The 92% accuracy gate is an educational threshold, not evidence of clinical safety.

## Testing and responsible use

Run `python -m pytest -v` after generating model artifacts. GitHub Actions is configured to train the model, run tests and build the Docker image. This prototype is not clinically validated and must not be used for diagnosis or treatment decisions. Use only public dataset examples or synthetic inputs; the application stores submitted feature values in SQLite. Model scores are not validated clinical probabilities.

---

## 8. License & Contributions
Distributed under the MIT License. See `LICENSE` and `CONTRIBUTING.md` for more information.
