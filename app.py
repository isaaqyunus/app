import pandas as pd
import math
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = (pd.read_csv("datasets/nba2425/database_24_25.csv", parse_dates=["Data"])
        .rename(columns={"Data":"Date"}))
df['FantasyScore'] = (df['PTS'] * 1) + (df['TRB'] * 1.2) + (df['AST'] * 1.5) + (df['STL'] * 3.0) + (df['BLK'] * 3.0) - (df['TOV'] * 1.0)
df['PrevDate']   = df.groupby('Player')['FantasyScore'].shift(1)
df['groupby10'] = (
    df
    .groupby('Player')['FantasyScore']
    .transform(lambda s: s.shift(1).rolling(9).mean())
)
df['RestDays'] = df.groupby('Player')['Date'].diff().dt.days
df['B2B'] = (df['RestDays'] == 1).astype(int)

# True Shooting % and Effective FG %
#df['TS'] = df['PTS'] / (2 * (df['FGA'] + 0.44 * df['FTA']))
#df['eFG'] = (df['FG'] + 0.5 * df['3P']) / df['FGA']
 
#Usg Rates
df['Poss']     = df['FGA'] + 0.44 * df['FTA'] + df['TOV']
df['TeamPoss'] = df.groupby(['Date','Tm'])['Poss'].transform('sum')
df['UsageRate']= df['Poss'] / df['TeamPoss']

dr = pd.read_csv(r"datasets\nba2425\team_summaries.csv")
dr = dr[(dr['season'] == 2025) & (dr['lg'] == 'NBA')]
dr = dr[['abbreviation','d_rtg',
       'opp_e_fg_percent','opp_tov_percent',
       'opp_drb_percent','opp_ft_fga',
       'pace']]
dr = dr.dropna(subset=['abbreviation', 'd_rtg'])

# Normalize just in case
df['Opp'] = df['Opp'].str.strip().str.upper()
dr['abbreviation'] = dr['abbreviation'].str.strip().str.upper()

df = df.merge(dr, how='left', left_on='Opp', right_on='abbreviation')

df_model = df.dropna(subset=['PrevDate','groupby10', 'd_rtg', 'Poss', 'TeamPoss', 'UsageRate']).copy()
df_model['target'] = df_model.groupby('Player')['FantasyScore'].shift(-1)
df_model = df_model.dropna(subset=['target'])


X = df_model[['PrevDate','groupby10','d_rtg','UsageRate']]  # only past‐based features
y = df_model['target'] 

train_cutoff = pd.Timestamp('2025-01-01')
train_idx = df_model['Date']  <  train_cutoff
X_train = X[train_idx]
X_test  = X[~train_idx]
y_train = y[train_idx]
y_test  = y[~train_idx]

model = LinearRegression().fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nMean Squared Error:", mse)
print("R^2 Score:", r2)

def formula_projection(pts, trb, ast, stl, blk, tov):
    return (pts * 1.0
          + trb * 1.2
          + ast * 1.5
          + stl * 3.0
          + blk * 3.0
          - tov * 1.0)

def compute_trade_values(df_model, side_list, model):
    features = ['PrevDate','groupby10','d_rtg','UsageRate']
    preds = []
    rows = []
    for i in side_list:
        player_rows = df_model[df_model['Player'] == i]
        player_rows = player_rows.sort_values('Date')
        last_row = player_rows.iloc[-1]
        feat_df = pd.DataFrame([last_row[features].values], columns=features)
        pred = model.predict(feat_df)[0]
        preds.append(pred)
        rows.append(last_row)
    sum_preds = sum(preds)
    return sum_preds, pd.DataFrame(rows)

    
def render_trade_values(sum_a, sum_b, df_a, df_b):
    total = sum_a + sum_b
    if total > 0:
        grade_a = (sum_a / total) * 100
        grade_b = (sum_b / total) * 100

    else:
        grade_a = grade_b = 50.0

    grade_a = round(grade_a)
    grade_b = round(grade_b)

    st.write("**Side A**")
    #st.dataframe(df_a[['Player', 'Predicted']], width=300)
    st.write(f"**AI Predicted Overall Side A:** {grade_a}")
    st.write("**Side B**")
    #st.dataframe(df_b[['Player', 'Predicted']], width=300)
    st.write(f"**AI Predicted Overall Side B:** {grade_b}")

    gain = grade_a - grade_b
    if(gain > 0):
        st.success("Side A wins this trade!")
    elif(gain < 0):
        gain = sum_b - sum_a
        st.success("Side B wins this trade!")
    else:
        st.info("This trade is perfectly balanced!")
    
    fig, ax = plt.subplots()
    ax.bar(["Side A", "Side B"], [grade_a, grade_b])
    ax.set_ylabel("Projected Grade")
    ax.set_title('Trade Value Comparison')
    st.pyplot(fig)

#Frontend
st.title("statline.ai 🏀")
st.sidebar.header("Navigation")

menu = st.sidebar.selectbox("Choose a tool", ["Home", "Matchup Analyzer", "Trade Evaluator", "Player Projection"])


if menu == "Home":
    st.subheader("Welcome to Statline!")
    st.write("Your go-to AI assistant for smarter fantasy basketball decisions — from trade insights to matchup breakdowns and player projections.")
    st.image("https://i.ebayimg.com/images/g/WQ8AAOSwhCFfEndQ/s-l1200.jpg")


elif menu == "Player Projection":
    st.subheader("Player Projection")
    st.write("Enter player stats to get a fantasy score projection:")

    pts = st.number_input("**Points per Game (PTS)**", min_value=0.0, value=20.0)
    reb = st.number_input("**Rebounds per Game (REB)**", min_value = 0.0, value = 5.0)
    ast = st.number_input("**Assist per Game (AST)**", min_value = 0.0, value = 5.0)
    stl = st.number_input("**Steals per Game (STL)**", min_value = 0.0, value = 2.0)
    blk = st.number_input("**Blocks per Game (BLK)**", min_value = 0.0, value = 1.0)
    tov = st.number_input("**Turnovers per Game (TOV)**", min_value = 0.0, value = 2.0)

    if st.button("Predict Fantasy Score"):
        projection = formula_projection(pts, reb, ast, stl, blk, tov)
        st.success(f"AI Predicted Points: {projection:.2f}")

elif menu == "Trade Evaluator":
    st.subheader("Fantasy Trade Evaluator")
    st.write("Compare both sides of a trade and see who comes out on top.")    
    players_list = df['Player'].unique().tolist()
    side_a_input = st.text_input("Side A: enter player names (comma‑separated)")
    side_b_input = st.text_input("Side B: enter player names (comma‑separated)")

    # Side A parsing
    side_a_names = [name.strip() for name in side_a_input.split(',') if name.strip()]
    side_a_list = []
    invalid_a = []
    for name in side_a_names:
        if name in players_list:
            side_a_list.append(name)
        else:
            invalid_a.append(name)
    if invalid_a:
        st.warning(f"These names aren’t in the roster: {invalid_a}")

    # Side B parsing (same pattern)
    side_b_names = [name.strip() for name in side_b_input.split(',') if name.strip()]
    side_b_list = []
    invalid_b = []
    for name in side_b_names:
        if name in players_list:
            side_b_list.append(name)
        else:
            invalid_b.append(name)
    if invalid_b:
        st.warning(f"These names aren’t in the roster: {invalid_b}")

    st.write("Players to trade away:", side_a_list)
    st.write("Players to receive:", side_b_list)


    if st.button("Evaluate Trade"):
        if not side_a_list or not side_b_list:
            st.error("Enter at least one valid player on each side.")
        else:
            # Computes with model
            sum_a, df_a = compute_trade_values(df_model, side_b_names, model)
            sum_b, df_b = compute_trade_values(df_model, side_a_names, model)
            render_trade_values(sum_a, sum_b, df_a, df_b)

elif menu == "Matchup Analyzer":
    st.subheader("Matchup Analyzer")
    st.write("See how a player is expected to perform against their next opponent.")
    player = st.selectbox("**Player**", df['Player'].unique().tolist())
    opponent = st.selectbox("**Opponent**", df['Opp'].unique().tolist())
    
    if st.button("Analyze Matchup"):
        last = df_model[df_model['Player'] == player].sort_values('Date').iloc[-1]
        # Opponent defensive rating
        opp_drtg = dr.loc[dr['abbreviation']==opponent, 'd_rtg'].iloc[0]

        # Build feature vector
        feat = pd.DataFrame([[last['PrevDate'], last['groupby10'], opp_drtg, last['UsageRate']]],
                       columns=['PrevDate', 'groupby10', 'd_rtg', 'UsageRate'])

        # Baseline ML projection
        baseline = model.predict(feat)[0]
        # Delta vs. season average & percent change
        season_avg = df.loc[df['Player']==player, 'FantasyScore'].mean()
        k = baseline / season_avg if season_avg else 1.0
        player_df = df[df['Player'] == player]
        avg_stats = player_df[['PTS','TRB','AST','STL','BLK','TOV']].mean()
        expected = (avg_stats * k).round(1)

        # Expected stat line
        stat_line = (
            f"{avg_stats['PTS']:.1f} PTS | "
            f"{avg_stats['TRB']:.1f} REB | "
            f"{avg_stats['AST']:.1f} AST | "
            f"{avg_stats['STL']:.1f} STL | "
            f"{avg_stats['BLK']:.1f} BLK | "
            f"{avg_stats['TOV']:.1f} TOV"
        )

        # Display
        st.write(f"**Predicted Fantasy Score:** {baseline:.2f} pts")
        st.write(f"**Season Average:** {season_avg:.1f} pts  (Δ {(baseline-season_avg):+.1f})")
        st.write(f"**Opponent Defense:** {opponent} DRtg = {opp_drtg:.1f}")
        st.write(f"**Projected Stats:** {expected.PTS} PTS | {expected.TRB} REB | "
                 f"{expected.AST} AST | {expected.STL} STL | "
                 f"{expected.BLK} BLK | {expected.TOV} TOV")

        # 10) Bar chart
        fig, ax = plt.subplots()
        ax.bar(["Season Avg","Model"], [season_avg, baseline])
        ax.set_ylabel("Fantasy Points")
        st.pyplot(fig)
