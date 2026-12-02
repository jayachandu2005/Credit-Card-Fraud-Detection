# Credit Card Fraud Detection

An end-to-end Machine Learning project that detects fraudulent credit card transactions using classification algorithms. The project includes data ingestion, preprocessing, model comparison, cross-validation, hyperparameter tuning, model evaluation, and transaction prediction through a Streamlit web application.

## 1. Project Overview

Credit card fraud is a major challenge in financial transactions. This project uses Machine Learning techniques to identify potentially fraudulent credit card transactions and distinguish them from legitimate transactions.

The main objective is to build a classification system that can detect fraudulent transactions from a highly imbalanced dataset.

## 2. Problem Statement

The dataset contains a highly imbalanced distribution of legitimate and fraudulent transactions. Fraudulent transactions represent a very small proportion of the total dataset, making accurate detection challenging.

This project compares multiple classification algorithms and evaluates their performance using different metrics, including ROC-AUC, PR-AUC, Precision, Recall, and F1-score.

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

The dataset contains the following input features:

- `Time`
- `V1` to `V28`
- `Amount`

The V1 to V28 features are PCA-transformed numerical features.

Because the dataset is highly imbalanced, accuracy alone is not sufficient to evaluate the model.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Git and GitHub

**Machine Learning Algorithms:**

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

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
├── reports/
│   └── unit5_model_comparison.csv
│
├── logs/
│
├── notebooks/
│   └── Credit_Card_Fraud_Detection.ipynb
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   ├── model_trainer.py
│   │   ├── model_trainer_backup.py
│   │   └── unit5_model_trainer.py
│   │
│   ├── pipeline/
│   │   ├── train_pipeline.py
│   │   ├── unit5_train_pipeline.py
│   │   └── predict_pipeline.py
│   │
│   ├── exception.py
│   ├── logger.py
│   └── __init__.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Machine Learning Workflow

1. **Data Ingestion:** Load the credit card dataset, validate the target column, and split the data into training and testing sets using stratified sampling.

2. **Data Transformation:** Handle missing values, scale numerical features, and prepare the data for model training.

3. **Model Training:** Train classification models using Logistic Regression and Random Forest in the initial training experiment.

4. **Model Comparison:** Compare Logistic Regression, Random Forest, and XGBoost using 5-fold Stratified Cross-Validation.

5. **Hyperparameter Tuning:** Apply GridSearchCV to find the best hyperparameters for the selected model.

6. **Model Evaluation:** Evaluate the selected model using the test dataset and calculate ROC-AUC, PR-AUC, Precision, Recall, F1-score, and the confusion matrix.

7. **Model Saving:** Save the trained model and preprocessing object for future predictions.

8. **Prediction:** Load the saved model and preprocessing object to classify new transactions.

9. **Web Application:** Use Streamlit to provide a user interface for transaction predictions.

## 7. Initial Model Performance

The initial training experiment compared Logistic Regression and Random Forest using validation PR-AUC.

### Validation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| PR-AUC | 0.6791 | 0.8071 |
| Precision | 0.0599 | 0.9062 |
| Recall | 0.8861 | 0.7342 |
| F1-score | 0.1122 | 0.8112 |

Random Forest achieved the highest validation PR-AUC and was selected in the initial training experiment.

### Initial Random Forest Test Results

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

The initial Random Forest model correctly identified 76 out of 98 fraudulent transactions in the test dataset.

## 8. Unit 5 – Model Comparison and Hyperparameter Tuning

Unit 5 focuses on comparing multiple machine learning algorithms, performing cross-validation, tuning model hyperparameters, and evaluating the final selected model.

### 8.1 Models Compared

Three classification algorithms were compared:

- Logistic Regression
- Random Forest
- XGBoost

### 8.2 5-Fold Cross-Validation

StratifiedKFold was used with 5 splits and shuffling enabled.

ROC-AUC was used as the scoring metric to compare model performance.

**Cross-Validation Results**

| Model | Mean ROC-AUC | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 0.9825 | 0.0101 |
| Random Forest | 0.9525 | 0.0149 |
| XGBoost | 0.9797 | 0.0090 |

Logistic Regression achieved the highest mean cross-validation ROC-AUC of 0.9825.

Therefore, Logistic Regression was selected as the candidate model for hyperparameter tuning.

### 8.3 Hyperparameter Tuning Using GridSearchCV

GridSearchCV was used to find the best hyperparameter for Logistic Regression.

**Configuration:**

- Model: Logistic Regression
- Parameter: `C`
- Values tested: `0.01`, `0.1`, `1`, `10`
- Cross-validation folds: 5
- Scoring metric: ROC-AUC

**Best Parameters:**

```python
{'C': 1}
```

- Best Cross-Validation ROC-AUC: 0.9825

### 8.4 Final Unit 5 Test Results

The tuned Logistic Regression model was evaluated using the test dataset.

| Metric | Score |
|---|---:|
| ROC-AUC | 0.9721 |
| PR-AUC | 0.7190 |
| Precision | 0.0610 |
| Recall | 0.9184 |
| F1-score | 0.1144 |

### 8.5 Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 55,478 | 1,386 |
| Actual Fraud | 8 | 90 |

The tuned Logistic Regression model detected 90 out of 98 fraudulent transactions and missed 8 fraudulent transactions.

However, it also produced 1,386 false positives. This means that many legitimate transactions were incorrectly classified as fraudulent.

**Observation:** Logistic Regression achieved the highest cross-validation ROC-AUC, but its test precision was low. This demonstrates that selecting a model based only on ROC-AUC does not guarantee the best practical fraud detection performance.

The initial Random Forest experiment and Unit 5 experiment are separate training runs. Their results are documented separately.

## 9. Model Artifacts and Reports

The project saves the following files:

- `artifacts/raw.csv` – Processed raw dataset.
- `artifacts/train.csv` – Training dataset.
- `artifacts/test.csv` – Testing dataset.
- `artifacts/preprocessor.pkl` – Saved preprocessing object.
- `artifacts/model.pkl` – Currently saved Unit 5 tuned Logistic Regression model.
- `reports/unit5_model_comparison.csv` – Cross-validation comparison results.

## 10. Environment Setup

Create and activate the Conda environment:

```bash
conda create -n creditcard-ml python=3.12
conda activate creditcard-ml
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset inside the following directory:

```text
data/creditcard.csv
```

## 11. Running the Project

### Run the Initial Training Pipeline

```bash
python -m src.pipeline.train_pipeline
```

This executes the initial data ingestion, transformation, model training, model selection, and evaluation workflow.

### Run the Unit 5 Training Pipeline

```bash
python -m src.pipeline.unit5_train_pipeline
```

This performs:

- Model comparison
- 5-fold cross-validation
- Model selection
- Hyperparameter tuning using GridSearchCV
- Final test evaluation
- Model saving

### Run the Streamlit Web Application

```bash
streamlit run app.py
```

The Streamlit application provides an interface to enter transaction feature values and view the predicted transaction class and fraud probability.

## 12. Future Improvements

- Improve fraud detection precision.
- Reduce false positive predictions.
- Perform decision threshold tuning.
- Add feature importance visualizations.
- Add sample transaction selection.
- Improve the Streamlit dashboard with additional performance charts.
- Add prediction history and downloadable reports.

## 13. Conclusion

This project demonstrates an end-to-end Machine Learning workflow for credit card fraud detection.

It includes data ingestion, preprocessing, model training, model comparison, cross-validation, hyperparameter tuning, evaluation, and prediction.

The Unit 5 experiment compared Logistic Regression, Random Forest, and XGBoost. Logistic Regression achieved the highest mean cross-validation ROC-AUC and was selected for hyperparameter tuning.

The evaluation also highlights the importance of considering multiple performance metrics when building fraud detection systems, especially when working with highly imbalanced datasets.
