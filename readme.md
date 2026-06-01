# 🤖 Customer Complaint Classification and Resolution Insights

## 📌 Project Overview

This  project is an AI-powered NLP system that classifies customer complaints into different financial categories using Machine Learning and Natural Language Processing techniques.

The system analyzes customer complaint text and predicts the most relevant complaint category. It also provides complaint trend insights and Explainable AI-based prediction interpretation using LIME.


## 🚀 Features

* NLP-based complaint classification
* TF-IDF text vectorization
* Machine Learning prediction system
* Explainable AI using LIME
* Complaint analytics dashboard
* Complaint trend visualization
* Streamlit interactive web application
* Professional dashboard UI

## 🛠 Technologies Used

* Python
* Streamlit
* Scikit-learn
* Pandas
* Matplotlib
* LIME
* NLP (TF-IDF)

## 📂 Dataset

The project uses a processed customer complaint dataset containing financial complaint narratives and categories.

### Complaint Categories:

* Credit Card
* Credit Reporting
* Debt Collection
* Retail Banking
* Mortgages and Loans

## ⚙ Machine Learning Workflow

1. Data Collection
2. Data Preprocessing
3. Text Cleaning
4. TF-IDF Feature Engineering
5. Train-Test Split
6. Logistic Regression Model Training
7. Model Evaluation
8. Explainable AI Integration
9. Streamlit Dashboard Development

## 📊 Model Performance

* Model: Logistic Regression
* Accuracy: **87.1%**

### Evaluation Metrics:

* Precision
* Recall
* F1-Score

## Live Demo

Streamlit Deployment:

https://customer-complaint-classifier-mohit.streamlit.app/

## 🧠 Explainable AI

Used LIME (Local Interpretable Model-Agnostic Explanations) to explain model predictions and identify important words influencing classification results.

## ▶ How to Run the Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Streamlit App

```bash
streamlit run streamlit_app.py
```
This installs the latest version available.

## 📈 Dashboard Features

* Complaint category prediction
* AI confidence score
* Important keyword explanations
* Complaint category trend graphs
* Complaint distribution pie chart

## 📁 Project Structure

```plaintext
Complaint Classifier/
│
├── data/
│   └── complaints_processed.csv
│
├── models/
│   ├── complaint_model.pkl
│   └── vectorizer.pkl
│
├── streamlit_app.py
├── train_model.py
├── requirements.txt
└── README.md
```

## 🌐 Future Improvements

* SHAP Explainability Integration
* Real-time complaint monitoring
* Cloud deployment enhancements
* Deep Learning NLP models
* Complaint priority recommendation system

## 👨‍💻 Developed By

- Mohit Maurya

## 📌 Domain

Customer Support / Financial Services NLP
