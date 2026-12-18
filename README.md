# card-fraud-detection
Machine learning system for detecting fraudulent credit card transactions. Handles extreme class imbalance using PR-AUC, SMOTE, and XGBoost, with a Streamlit demo.


Financial Fraud Detection

This project builds a machine learning model that identifies fraudulent financial transactions. Fraud is rare in real data (about 0.17% of transactions in our dataset), so the main challenge is detecting the few fraudulent cases without flagging too many legitimate ones.

Dataset: Credit Card Fraud Detection (ULB) from Kaggle, with 284,807 transactions, of which 492 are fraudulent. Features V1 to V28 are PCA-transformed for privacy, along with Time and Amount.

Approach:

Exploratory data analysis and duplicate removal
Stratified train/test split and scaling fitted only on training data to prevent leakage
Handling class imbalance with class weights and SMOTE, compared within cross-validation
Comparing Logistic Regression, Random Forest, XGBoost, and LightGBM
Tuning hyperparameters and selecting a decision threshold from training data
Explaining predictions with SHAP

Evaluation: Accuracy is not used because it is misleading on imbalanced data. The main metric is PR-AUC, supported by Precision, Recall, F1, and the confusion matrix.

Results: (fill in after training)

Model	PR-AUC	Recall (fraud)	Precision (fraud)
Baseline (Logistic Regression)			
Final model (XGBoost)		

project structure:
 
├── data/            # dataset link or instructions (raw data not committed if large)
├── notebooks/       # main analysis notebook
├── app.py           # Streamlit demo
├── fraud_model.pkl  # saved model
├── requirements.txt
└── README.md
How to run:
pip install -r requirements.txt
streamlit run app.py
