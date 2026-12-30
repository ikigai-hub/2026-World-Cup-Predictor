"""World Cup 2026 Match Predictor — Streamlit app.

Wraps the Poisson goal model in src/ into an interactive page:
pick two teams and get win/draw/loss probabilities, expected goals,
the scoreline probability matrix and the most likely scorelines.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from data_loader import load_matches  # noqa: E402
from poisson_model import (  # noqa: E402
    compute_ratings,
    predict_match,
    scoreline_matrix,
)

DATA_URL = (
    "https://raw.githubusercontent.com/openfootball/worldcup.json/"
    "master/2026/worldcup.json"
)

st.set_page_config(
    page_title="World Cup 2026 Match Predictor",
    page_icon="⚽",
    layout="wide",
)


@st.cache_data(show_spinner="Fetching tournament data…")
def get_data(url: str):
    """Load completed matches and compute team attack/defence ratings."""
    df = load_matches(url)
    df = df.dropna(subset=["goal1", "goal2"]).reset_index(drop=True)
    df["goal1"] = df["goal1"].astype(int)
    df["goal2"] = df["goal2"].astype(int)
    ratings = compute_ratings(df)
    avg_goals = float(df["goal_total"].mean())
    return df, ratings, avg_goals


df, ratings, avg_goals = get_data(DATA_URL)
teams = sorted(ratings["team"].tolist())

st.title("World Cup 2026 Match Predictor")
st.caption(
    "A Poisson goal model: each team's scoring and conceding rates become "
    "attack/defence ratings, which give expected goals (λ) for any matchup. "
    "Data: completed 2026 World Cup matches, re-fetched from openfootball."
)

# ---------------------------------------------------------------- team pickers
DEFAULT_HOME = "France" if "France" in teams else teams[0]
DEFAULT_AWAY = "Morocco" if "Morocco" in teams else teams[-1]

col_home, col_away = st.columns(2)
with col_home:
    team1 = st.selectbox("Team 1", teams, index=teams.index(DEFAULT_HOME))
with col_away:
    team2 = st.selectbox("Team 2", teams, index=teams.index(DEFAULT_AWAY))

if team1 == team2:
    st.warning("Pick two different teams.")
    st.stop()

# ------------------------------------------------------------------- prediction
result = predict_match(team1, team2, ratings, avg_goals)

c1, c2, c3 = st.columns(3)
c1.metric(f"{team1} win", f"{result['prob_team1_win']:.1%}")
c2.metric("Draw", f"{result['prob_draw']:.1%}")
c3.metric(f"{team2} win", f"{result['prob_team2_win']:.1%}")

st.caption(
    f"Expected goals — {team1}: **{result['lambda1']:.2f}**, "
    f"{team2}: **{result['lambda2']:.2f}** · "
    f"tournament average: {avg_goals:.2f} goals/game"
)

# --------------------------------------------------------------- scoreline grid
MAX_GOALS = 6
matrix = scoreline_matrix(result["lambda1"], result["lambda2"], max_goals=MAX_GOALS)

left, right = st.columns([3, 2])

with left:
    st.subheader("Scoreline probabilities")
    labels = np.where(matrix < 0.005, "", np.round(matrix * 100, 1).astype(str) + "%")
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.heatmap(
        matrix,
        annot=labels,
        fmt="",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "Probability"},
    )
    ax.set_xlabel(f"{team2} goals")
    ax.set_ylabel(f"{team1} goals")
    ax.set_title(f"Scoreline probability — {team1} vs {team2}")
    st.pyplot(fig, width="stretch")
    plt.close(fig)

with right:
    st.subheader("Most likely scorelines")
    rows = [
        {
            "Scoreline": f"{team1} {i}–{j} {team2}",
            "Probability": float(matrix[i, j]),
        }
        for i in range(MAX_GOALS)
        for j in range(MAX_GOALS)
    ]
    top = (
        pd.DataFrame(rows)
        .sort_values("Probability", ascending=False)
        .head(8)
        .reset_index(drop=True)
    )
    top.index = top.index + 1
    top["Probability"] = top["Probability"].map(lambda p: f"{p:.1%}")
    st.table(top)

    # Winner edge: probability the favourite wins (ignoring draw)
    if result["prob_team1_win"] >= result["prob_team2_win"]:
        fav, p_fav = team1, result["prob_team1_win"]
    else:
        fav, p_fav = team2, result["prob_team2_win"]
    st.info(f"Favourite: **{fav}** ({p_fav:.0%} win probability)")

# -------------------------------------------------------------------- raw inputs
with st.expander("Team ratings used in the model"):
    view = ratings.sort_values("attack", ascending=False).reset_index(drop=True).copy()
    view["attack"] = view["attack"].round(2)
    view["defence"] = view["defence"].round(2)
    view.columns = ["Team", "Attack", "Defence"]
    st.dataframe(view, width="stretch", hide_index=True)

with st.expander(f"Completed matches used ({len(df)})"):
    matches = df[["round", "date", "team1", "goal1", "goal2", "team2"]].copy()
    matches.columns = ["Round", "Date", "Team 1", "Goals", "Goals ", "Team 2"]
    st.dataframe(matches, width="stretch", hide_index=True)

st.divider()
st.caption(
    "Method: Poisson regression on goals; attack and defence ratings are "
    "smoothed (k = 3) toward the tournament average to temper small samples. "
    "Limitations: teams' ratings are independent of the opponent, draws inflate "
    "at low expected goals, and the model predicts scorelines, not scorers."
)
