# =========================
# imports
# =========================

import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score
from pathlib import Path

predictors = ["venue_code", "opp_code", "hour", "day_code"]

# =========================
# functions
# =========================

@st.cache_data
def load_matches():
    csv_path = Path(__file__).parent / "data" / "matches.csv"
    return pd.read_csv(csv_path)

def rolling_averages(group, cols, new_cols, roll_num):
  group = group.sort_values("date")
  rolling_stats = group[cols].rolling(roll_num, closed='left').mean()
  group[new_cols] = rolling_stats
  group = group.dropna(subset=new_cols)
  return group

def make_predictions(data, predictors):
  rf = RandomForestClassifier(n_estimators=50, min_samples_split=10, random_state=1)
  train = data[data["date"] < '2023-08-11']
  test = data[data["date"] >= '2023-08-11']
  rf.fit(train[predictors], train["target"])
  preds = rf.predict(test[predictors])
  combined = test[["date", "team", "opponent", "result"]].copy()
  combined["actual"] = test["target"].astype(int)
  combined["predicted"] = preds.astype(int)
  precision = precision_score(test["target"], preds, zero_division=0)
  return combined, precision

def team_view(combined, team):
  team_df = combined[combined["team"] == team].reset_index(drop=True)
  team_precision = precision_score(team_df["actual"], team_df["predicted"], zero_division=0)

  display_df = team_df.copy()
  display_df["actual"] = team_df["actual"].map({1: "WIN", 0: "NO WIN"})
  display_df["predicted"] = team_df["predicted"].map({1: "WIN", 0: "NO WIN"})
  display_df["date"] = pd.to_datetime(display_df["date"]).dt.date
  display_df = display_df[["date", "team", "opponent", "result", "predicted", "actual"]]

  predicted_win_count = (team_df["predicted"] == 1).sum()
  correct_predicted_wins = ((team_df["predicted"] == 1) & (team_df["actual"] == 1)).sum()

  return display_df, team_precision, predicted_win_count, correct_predicted_wins

@st.cache_data
def build_predictions(matches, roll_num):
    df= matches.copy()

    df = df.drop(columns=["Unnamed: 0", "comp", "attendance", "captain", "formation", "referee", "match report", "notes", "season"], errors="ignore")

    df["date"] = pd.to_datetime(df["date"])
    df["season_year"] = df["date"].dt.year + (df["date"].dt.month >= 8).astype(int)
    df["day_code"] = df["date"].dt.dayofweek
    df["venue_code"] = df["venue"].astype("category").cat.codes
    df["opp_code"] = df["opponent"].astype("category").cat.codes
    df["hour"] = df["time"].str.replace(":.+", "", regex=True).astype("int")
    df["target"] = (df["result"] == "W").astype("int")

    df = df.drop_duplicates(subset=["team", "date", "opponent", "venue"], keep="first")
    df = df.reset_index(drop=True)

    cols = ["gf", "ga", "xg", "xga", "poss", "sh", "sot", "dist", "fk", "pk", "pkatt"]
    new_cols = [f"{c}_rolling" for c in cols]

    matches_rolling = df.groupby(["team", "season_year"]).apply(lambda x: rolling_averages(x, cols, new_cols, roll_num)).reset_index(drop=True)
    combined_matches, precision = make_predictions(matches_rolling, predictors + new_cols)

    return combined_matches, precision

# =========================
# UI
# =========================

st.title("English Premier League Team Win Projector")
st.caption("RandomForest + rolling averages. Test split: date >= 2023-08-11.")
st.markdown("""
### Welcome
This tool predicts whether a team will **win** or **not win** a match using a RandomForest model.

- Features: rolling averages of match stats + basic context (home/away, opponent, kickoff time)
- **Training data**: 2019-08-09 → 2023-08-10 (4 full seasons)
- **Test data**: 2023-08-11 → 2024-05-19 (2023-24 season)
""")


matches = load_matches()

st.sidebar.header("Controls")
roll_num = st.sidebar.slider("Rolling window (matches)", min_value=1, max_value=10, value=5, step=1)

combined_matches, precision = build_predictions(matches, roll_num)
st.metric("Overall precision", f"{precision:.3f}")

teams = sorted(combined_matches["team"].unique())
team_options = ["Select a team"] + teams
selected_team = st.sidebar.selectbox("Select team", team_options, index=0)
if selected_team != "Select a team":
    team_df, team_precision, predicted_win_count, correct_predicted_wins = team_view(combined_matches, selected_team)
    st.metric(f"{selected_team} precision", f"{team_precision:.3f}")

    if predicted_win_count ==0:
        st.info("Model didn't predict any wins for this team with this rolling window.")
    else:
        col1, col2 = st.columns(2)
        col1.metric("Predicted wins", predicted_win_count)
        col2.metric("Correct predicted wins", correct_predicted_wins)

    st.dataframe(team_df)
else:
    st.info("Pick a team to see match-by-match predictions and team precision.")