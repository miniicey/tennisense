"""
TenniSense AI — Main Pipeline
==============================
Runs the full end-to-end pipeline:
  1. Data generation
  2. Feature engineering
  3. Model training (Logistic Regression + MLP)
  4. Visualisation dashboard
  5. Player recommendations
  6. Example match prediction

Usage:
  python main.py
  python main.py --seasons 6 --matches 1200 --player "Rafael Nadal"
"""

import argparse
import os
import sys

# make src importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_generator  import generate_dataset
from preprocessing   import TenniSensePreprocessor
from models          import TenniSenseModels
from visualisation   import build_dashboard, plot_prediction_probability
from recommendation  import RecommendationEngine


# paths
BASE_DIR   = os.path.dirname(__file__)
DATA_PATH  = os.path.join(BASE_DIR, "data",    "atp_matches.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def run_pipeline(n_seasons: int = 6,
                 matches_per_season: int = 1200,
                 player: str = "Rafael Nadal"):

    print("\n" + "█"*65)
    print("  ⚡ TenniSense AI — Full Pipeline")
    print("█"*65 + "\n")

    # step 1: data
    print("▶  Step 1/5 — Data Generation")
    # use 10 seasons for richer elo convergence & better accuracy
    df = generate_dataset(
        n_seasons=max(n_seasons, 10),
        matches_per_season=matches_per_season,
        save_path=DATA_PATH,
    )
    print(f"   {len(df):,} matches  |  {df['year'].min()}–{df['year'].max()}\n")

    # step 2: feature engineering
    print("▶  Step 2/5 — Feature Engineering")
    preprocessor = TenniSensePreprocessor()
    X, y = preprocessor.engineer_features(df)
    X_train_raw, X_test_raw, y_train, y_test = preprocessor.train_test_split(X, y)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test  = preprocessor.transform(X_test_raw)
    preprocessor.save(os.path.join(MODEL_DIR, "preprocessor.pkl"))
    print(f"   Train: {X_train.shape}  |  Test: {X_test.shape}\n")

    # step 3: model training
    print("▶  Step 3/5 — Model Training")
    model_engine = TenniSenseModels(output_dir=OUTPUT_DIR)
    results = model_engine.train_all(X_train, y_train, X_test, y_test)
    model_engine.save_models(model_dir=MODEL_DIR)

    # model evaluation plots
    model_engine.plot_model_comparison(y_test)
    model_engine.plot_feature_importance(list(X.columns))
    model_engine.plot_cv_scores()
    print()

    # step 4: dashboard
    print("▶  Step 4/5 — Visualisation Dashboard")
    build_dashboard(df, results, output_dir=OUTPUT_DIR)
    print()

    # step 5: player recommendation
    print("▶  Step 5/5 — Player Recommendations")
    engine = RecommendationEngine(df)

    # check player exists
    all_players = set(df["winner_name"]) | set(df["loser_name"])
    if player not in all_players:
        player = "Rafael Nadal"
        print(f"   Player not found, defaulting to {player}")

    engine.print_recommendations(player)
    engine.plot_player_report(player, output_dir=OUTPUT_DIR)

    # second player for comparison
    player2 = "Novak Djokovic"
    engine.plot_player_report(player2, output_dir=OUTPUT_DIR)

    # example prediction
    print("\n▶  Example: Predicting a single match …")
    import numpy as np

    # feature vector: nadal (p1=better-ranked) vs djokovic, roland garros sf, clay
    # ordered to match match_features (43 features)
    example_feat = np.array([[
        -3,     # rank_diff
        0.75,   # rank_ratio
        1200,   # rank_points_diff
        0.693,  # p1_rank_log
        1.386,  # p2_rank_log
        0.78,   # p1_surface_winrate
        0.65,   # p2_surface_winrate
        0.13,   # surface_winrate_diff
        0.60,   # h2h_win_rate
        0.72,   # p1_recent_winrate
        0.68,   # p2_recent_winrate
        0.04,   # form_diff
        0.75,   # p1_short_form
        0.60,   # p2_short_form
        0.15,   # short_form_diff
        0.75,   # p1_career_winrate
        0.72,   # p2_career_winrate
        0.03,   # career_winrate_diff
        1,      # surface_encoded (Clay=1)
        5,      # round_encoded (SF=5)
        3,      # tourney_level_encoded (Grand Slam=3)
        1.2,    # age_diff
        35.0,   # p1_age
        2,      # height_diff
        # historical serve stats
        0.002,  # hist_ace_rate_diff
       -0.001,  # hist_df_rate_diff
        0.02,   # hist_first_in_diff
        0.03,   # hist_first_won_diff
        0.04,   # hist_second_won_diff
        0.06,   # hist_bp_saved_diff
        0.75,   # p1_hist_1stW
        0.72,   # p2_hist_1stW
       -3.0,    # rank_x_surface
        0.04,   # form_x_surface
        0.60,   # h2h_x_surface
        # elo overall
        1900.0, # p1_elo
        1860.0, # p2_elo
        40.0,   # elo_diff
        0.56,   # elo_win_prob_p1
        # elo surface-specific (clay)
        1980.0, # p1_elo_surf
        1790.0, # p2_elo_surf
        190.0,  # elo_surf_diff
        0.73,   # elo_surf_win_prob_p1
    ]])

    example_scaled = preprocessor.scaler.transform(example_feat)
    _, proba_lr  = model_engine.predict("Logistic Regression",    example_scaled)
    _, proba_mlp = model_engine.predict("Neural Network (MLP)",   example_scaled)

    print(f"   Nadal vs Djokovic (Clay SF)")
    print(f"   Logistic Regression: {proba_lr[0]*100:.1f}% Nadal win probability")
    print(f"   Neural Network:      {proba_mlp[0]*100:.1f}% Nadal win probability")

    plot_prediction_probability(
        match_info={"p1": player, "p2": player2, "surface": "Clay"},
        proba_lr=float(proba_lr[0]),
        proba_mlp=float(proba_mlp[0]),
        output_dir=OUTPUT_DIR,
    )

    # summary
    print("\n" + "█"*65)
    print("  ✅ Pipeline Complete")
    print("█"*65)
    print(f"\n  Outputs saved to: {OUTPUT_DIR}/")
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        print(f"    • {fname}")
    print()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TenniSense AI Pipeline")
    parser.add_argument("--seasons",  type=int, default=6,     help="Number of seasons")
    parser.add_argument("--matches",  type=int, default=1200,  help="Matches per season")
    parser.add_argument("--player",   type=str, default="Rafael Nadal",
                        help="Player to generate report for")
    args = parser.parse_args()

    run_pipeline(
        n_seasons=args.seasons,
        matches_per_season=args.matches,
        player=args.player,
    )
