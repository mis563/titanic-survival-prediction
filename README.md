# Titanic Survival Prediction

## Project Overview
Binary classification to predict survival of Titanic passengers.

## Dataset
- Source: Kaggle Titanic Competition
- Rows: 891
- Features: 12 (after engineering: 11)

## Pipeline
1. EDA — explored nulls, distributions, class balance
2. Data Cleaning — handled nulls, extracted Title feature
3. Feature Engineering — created FamilySize, encoded categories
4. Train Test Split — 80/20 with stratify
5. RobustScaler — scaled numeric features
6. SMOTE — balanced imbalanced classes
7. Model Training — LR, DT, RF, XGBoost
8. Hyperparameter Tuning — GridSearchCV
9. Feature Selection — coefficient importance

## Results
| Model | ROC-AUC |
|-------|---------|
| Logistic Regression | 88% |
| Random Forest | 84.7% |
| XGBoost | 83% |
| Decision Tree | 77.6% |

## Winner
Logistic Regression — ROC-AUC 88%

## Tools Used
Python, Pandas, Sklearn, XGBoost, Imbalanced-learn, Joblib

## Key Learnings
- Title extraction from Name improved model performance
- SMOTE improved Recall even on mild imbalance (61:38)
- Simple models outperform complex on small datasets
