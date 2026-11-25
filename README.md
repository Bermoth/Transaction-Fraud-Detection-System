# Transaction Fraud Detection & Investigation System

An end-to-end fraud detection platform combining machine learning, transaction analysis, and investigation management to identify potentially fraudulent financial transactions and support their investigation.

## Overview

The Transaction Fraud Detection System is designed to assist in detecting suspicious financial transactions and managing the subsequent investigation process.

The platform integrates an XGBoost machine learning model with a FastAPI backend and a React frontend, providing users with tools to analyze transactions, review fraud predictions, and manage investigation cases.

The project consists of three main components:

- **Machine Learning:** Data preprocessing, feature engineering, model training, evaluation, and fraud prediction.
- **Backend:** REST API for model integration, transaction scoring, and investigation management.
- **Frontend:** Interactive interface for transaction monitoring, fraud analysis, and case management.

## Application Preview

### Dashboard

Overview of transaction activity, fraud statistics, and monitoring information.

![Dashboard](screenshots/dashboard.png)

### Transaction Analysis

Interface for reviewing transaction records and identifying suspicious activity.

![Transaction Analysis](screenshots/transactions.png)

### Investigation Management

Interface for creating, tracking, and managing fraud investigation cases.

![Investigation Management](screenshots/investigations.png)

### Fraud Prediction

Displays transaction prediction results and associated fraud classification.

![Fraud Prediction](screenshots/prediction.png)

## Key Features

### Fraud Detection
- Automated fraud classification using XGBoost.
- Fraud probability estimation for individual transactions.
- Configurable decision threshold.
- Data preprocessing and feature engineering.
- Model evaluation using classification metrics.

### Transaction Analysis
- Transaction data exploration.
- Identification of potentially fraudulent transactions.
- Access to transaction samples.
- Visualization of transaction statistics and prediction results.

### Investigation Management
- Creation and management of investigation cases.
- Case status tracking.
- Updating and deleting investigation records.
- Prevention of multiple open cases for the same transaction.
- Investigation closure requiring a final decision.

### Web Interface
- Interactive dashboard.
- Transaction monitoring interface.
- Fraud prediction results.
- Investigation case management.
- Integration with the backend API.

## Technology Stack

| Component | Technologies |
|---|---|
| Machine Learning | Python, XGBoost, Scikit-learn, Pandas |
| Backend | FastAPI, Pydantic, SQLAlchemy |
| Database | SQLite, PostgreSQL |
| Frontend | React, Vite, JavaScript |
| Visualization | Recharts |
| Development Tools | Git, GitHub, Docker |

## Machine Learning Pipeline

The fraud detection component follows a structured machine learning workflow:

1. **Data Preparation:** Loading, cleaning, and preprocessing transaction data.
2. **Feature Engineering:** Extracting relevant numerical and categorical features, including transaction amount transformations and time-based features.
3. **Data Splitting:** Dividing the dataset into stratified training, validation, and testing sets (70%, 15%, and 15%).
4. **Model Training:** Training and comparing classification models.
5. **Threshold Optimization:** Selecting a decision threshold to balance fraud detection and false positive rates.
6. **Model Evaluation:** Evaluating performance using Precision, Recall, F1-score, PR-AUC, and ROC-AUC.
7. **Model Integration:** Exporting the trained model and supporting artifacts for backend inference.

The trained model artifacts include:

- `xgboost_model.pkl`
- `threshold.pkl`
- `feature_columns.pkl`

## System Architecture

The application follows a modular architecture where the frontend communicates with the backend through REST API endpoints.

```text
                 User
                   |
                   v
            React Frontend
                   |
                REST API
                   |
                   v
            FastAPI Backend
              /         \
             v           v
      Fraud Detection  Investigation
          Model          Service
             |              |
             v              v
        Predictions      Database
```

## Project Structure

```text
Transaction-Fraud-Detection-System/
│
├── backend/                 # FastAPI application
│   ├── main.py              # API entry point
│   └── investigation/       # Case management
│
├── frontend/                # React application
│
├── models/                  # Trained model artifacts
│   ├── xgboost_model.pkl
│   ├── threshold.pkl
│   └── feature_columns.pkl
│
├── results/                 # Model evaluation results
│
├── src/                     # Machine learning source code
│
├── screenshots/             # Application screenshots
│   ├── dashboard.png
│   ├── transactions.png
│   ├── investigations.png
│   └── prediction.png
│
├── requirements.txt         # Python dependencies
└── README.md
```

## Getting Started

### Prerequisites

Make sure you have the following installed:

- Python 3.10+
- Node.js and npm
- Git
- PostgreSQL (optional, if using PostgreSQL instead of SQLite)

### 1. Clone the Repository

```bash
git clone https://github.com/Bermoth/Transaction-Fraud-Detection-System.git

cd Transaction-Fraud-Detection-System
```

### 2. Set Up the Backend

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start the backend:

```bash
cd backend
uvicorn main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 3. Set Up the Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Vite will display the local development URL in the terminal.

### 4. Database Configuration

The backend uses SQLite by default for investigation data persistence.

PostgreSQL can also be configured through the `DATABASE_URL` environment variable.

## API Overview

The backend provides REST endpoints for transaction prediction and investigation management.

| Endpoint | Description |
|---|---|
| `GET /health` | Checks API and model availability |
| `POST /predict` | Predicts whether a transaction is fraudulent |
| `GET /samples` | Retrieves transaction samples |
| `GET /dashboard` | Provides dashboard data |
| `/cases` | Investigation case management |

The investigation API supports creating, retrieving, updating, and deleting cases, as well as closing cases with a required final decision.

For detailed endpoint documentation, visit:

`http://127.0.0.1:8000/docs`

## Development Notes

- The application supports a demo mode using mock transaction data and browser local storage.
- The backend supports persistent investigation records.
- The trained machine learning model is loaded by the backend for inference.
- The original dataset is not included in the repository.

## Contributors

Developed as a collaborative university project.

**Team Members:**
- BELAANES Erij
- BEN HAJ SAAD Safa
- KHELIFI Souha

---

