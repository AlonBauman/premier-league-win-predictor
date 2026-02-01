# Premier League Win Projector ⚽

A Streamlit web application that predicts whether an English Premier League team will **win** or **not win** a match using a **Random Forest** model and **rolling-average feature engineering**.

---

## Overview

This project uses historical EPL match data to build time-aware features and train a machine learning model that predicts match outcomes. The app allows users to explore predictions by team and rolling window size through an interactive UI.

The goal of this project is to demonstrate:
- Feature engineering on time-series sports data
- Preventing data leakage in predictive modeling
- Model evaluation using precision
- Deploying an ML model with Streamlit

---

## How It Works

### Data & Feature Engineering
For each team and season:
- Rolling averages are computed for match statistics including:
  - goals for / against
  - expected goals (xG)
  - possession
  - shots, shots on target, distance, penalties
- Rolling windows are **left-closed** to ensure the current match is not included (avoids leakage)
- Additional contextual features:
  - home vs away
  - opponent encoding
  - kickoff hour
  - day of week

### Model
- Algorithm: RandomForestClassifier
- Training period: 2019-08-09 → 2023-08-10
- Test period: 2023-08-11 → 2024-05-19
- Evaluation metric: Precision  
  - Measures how often predicted wins are actually wins

---

## App Features

- Adjustable rolling window size (1–10 matches)
- Overall model precision display
- Team-level precision metrics
- Match-by-match prediction table
- Predicted wins vs correct predicted wins per team

---

## Example Results

- Overall precision generally falls in the **~0.54–0.61 range**, depending on the rolling window size
- Team-level performance varies based on consistency and sample size

---

## Project Structure
```
premier-league-win-predictor/
├── app.py
├── data/
│ └── matches.csv
├── requirements.txt
├── README.md
└── .gitignore
```
---

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```


The application will open at http://localhost:8501.

---

## Tech Stack

- Python
- pandas
- scikit-learn
- Streamlit

---

## Why This Project

I built this project to practice and demonstrate:
- Machine learning feature engineering on real-world sports data
- Correct handling of temporal data
- Evaluation beyond simple accuracy
- Turning a data science model into an interactive application

This project reflects the type of work I am interested in pursuing through data science and machine learning internships.

---

## Future Improvements

- Compare performance with baseline models (e.g., logistic regression)
- Output win probabilities instead of binary predictions
- Add additional evaluation metrics (recall, confusion matrix)
- Deploy publicly via Streamlit Community Cloud
