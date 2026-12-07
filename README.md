# Customer Churn Predictor

This project predicts whether a telecom customer is likely to leave the company (this is called "churn"). I built it using Python and machine learning, and made a simple web app where anyone can enter customer details and see the result.

## Why this project?

When customers leave, a company loses money. If we can find the customers who are likely to leave, the company can offer them a discount or better service to keep them.

## Dataset

Telco Customer Churn dataset from Kaggle. It has about 7,000 customers with details like contract type, monthly charges, tenure and services used.

## What I did

1. Cleaned the data (fixed the TotalCharges column, removed missing rows and the customer ID)
2. Explored the data with charts. Only about 27% of customers leave, so the data is imbalanced
3. Converted text columns into numbers and split the data into 80% training and 20% testing
4. Trained two models: Random Forest and Logistic Regression
5. Compared the two models and picked the better one
6. Built a web app using Streamlit

## Results

| Model               | Accuracy | Churn Precision | Churn Recall | Churn F1 |
| ------------------- | -------- | --------------- | ------------ | -------- |
| Random Forest       | 78.75%   | 0.62            | 0.51         | 0.56     |
| Logistic Regression | 80.38%   | 0.65            | 0.57         | 0.61     |

I selected **Logistic Regression** because it found more of the customers who actually left (higher recall) and had a better F1 score.

## Tools used

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaboren, Streamlit, Jupyter Notebook

## How to run it on your computer

1. Download or clone this repository
2. Open a terminal in the project folder and run:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

3. The app opens in your browser

## Project files

- `churn_predictor.ipynb` - the full analysis and model training
- `app.py ` - the Streamlit web app
- `model` - the saved trained model
- `telco_churn.csv ` - the dataset
- `requirements.txt` - the list of libraries needed

## Live demo

https://customer-churn-predictor-al3v2knodo6x8pzz9qljjs.streamlit.app/

## What I can imporve next

- Lower the prediction threshold to catch more customers who may leave
- Try other models like Gradient Boosting
- Handle the class imbalance more directly
