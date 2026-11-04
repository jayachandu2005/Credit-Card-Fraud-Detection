# Credit Card Fraud Detection

An end-to-end Machine Learning project that detects fraudulent credit card transactions using classification algorithms. The project includes data ingestion, preprocessing, model comparison, evaluation, and transaction prediction.

## 1. Project Overview

Credit card fraud is a major challenge in financial transactions. This project uses Machine Learning techniques to identify potentially fraudulent transactions and distinguish them from legitimate transactions.

The primary objective is to build a classification model that can detect fraudulent transactions while maintaining high precision and recall.

## 2. Problem Statement

The dataset contains a highly imbalanced distribution of legitimate and fraudulent transactions. Since fraudulent transactions represent a very small proportion of the total dataset, detecting them accurately is challenging.

This project compares multiple classification algorithms and selects the best-performing model using Precision-Recall AUC (PR-AUC).

## 3. Dataset Information

- Total Transactions: 284,807
- Total Columns: 31
- Input Features: 30
- Target Column: `Class`

**Target Variable:**
- `0` – Legitimate Transaction
- `1` – Fraudulent Transaction

**Class Distribution:**
- Legitimate Transactions: 284,315
- Fraudulent Transactions: 492

The dataset is highly imbalanced, making precision, recall, F1-score, and PR-AUC important evaluation metrics.

## 4. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Pickle
- Git and GitHub

**Machine Learning Algorithms:**
- Logistic Regression
- Random Forest Classifier

## 5. Project Structure

```text
credit-card-fraud-detection/
│
├── data/
│   └── creditcard.csv
│
├── artifacts/
│   ├── raw.csv
│   ├── train.csv
│   ├── test.csv
│   ├── preprocessor.pkl
│   └── model.pkl
│
├── logs/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── Credit_Card_Fraud_Detection.ipynb
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   │
│   ├── pipeline/
│   │   ├── train_pipeline.py
│   │   └── predict_pipeline.py
│   │
│   ├── exception.py
│   ├── logger.py
│   └── __init__.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 6. Machine Learning Workflow

1. **Data Ingestion:** Load the dataset, validate the target column, and split the data into training and testing sets.

2. **Data Transformation:** Handle missing values, scale numerical features, and prepare the data for model training.

3. **Model Training:** Train Logistic Regression and Random Forest classifiers.

4. **Model Selection:** Compare models using validation PR-AUC and select the best-performing model.

5. **Model Evaluation:** Evaluate the selected model using the untouched test dataset.

6. **Prediction:** Load the saved preprocessing object and trained model to predict whether a transaction is legitimate or fraudulent.

## 7. Model Performance

Two classification algorithms were evaluated.

### Validation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| PR-AUC | 0.6791 | 0.8071 |
| Precision | 0.0599 | 0.9062 |
| Recall | 0.8861 | 0.7342 |
| F1-score | 0.1122 | 0.8112 |

Random Forest achieved the highest validation PR-AUC and was selected as the final model.

### Final Test Results – Random Forest

| Metric | Score |
|---|---:|
| PR-AUC | 0.8559 |
| ROC-AUC | 0.9473 |
| Precision | 0.9500 |
| Recall | 0.7755 |
| F1-score | 0.8539 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,860 | 4 |
| Actual Fraud | 22 | 76 |

The model correctly identified 76 out of 98 fraudulent transactions in the test dataset.

## 8. Environment Setup

Create and activate the Conda environment:

```bash
conda create -n creditcard-ml python=3.12
conda activate creditcard-ml
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Place the dataset at:

```text
data/creditcard.csv
```

## 9. Running the Project

Run the complete training pipeline:

```bash
python -m src.pipeline.train_pipeline
```

This executes data ingestion, transformation, model training, model selection, and evaluation.

Run the prediction pipeline:

```bash
python