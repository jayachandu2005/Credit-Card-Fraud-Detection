# Credit Card Fraud Detection

## Project Overview
An end-to-end machine learning project for detecting fraudulent credit card transactions.

## Dataset
The dataset contains 284,807 transactions and 31 columns.
- Class = 0 -> Legitimate transaction
- Class = 1 -> Fraudulent transaction

The dataset is highly imbalanced.

## Environment Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run Data Ingestion
```bash
python -m src.components.data_ingestion
```

## Project Status
- [x] Project structure
- [x] Requirements
- [x] Logging
- [x] Custom exception handling
- [x] Data ingestion
- [ ] Exploratory Data Analysis
- [ ] Data transformation
- [ ] Model training
- [ ] Evaluation
- [ ] Deployment
