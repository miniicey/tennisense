"""
TenniSense AI - Feature Engineering & Preprocessing Pipeline
Transforms raw ATP match records into model-ready features.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
import os

# all feature names in the order they appear in the final vector
MATCH_FEATURES = [
    # ranking features
    "rank_diff",
    "rank_ratio",
    "rank_points_diff",
    "p1_rank_log",
    "p2_rank_log",
    # surface-specific rolling win rates
    "p1_surface_winrate",
    "p2_surface_winrate",
    "surface_winrate_diff",
    # head-to-head win rate
    "h2h_win_rate",
    # recent form using a long and short rolling window
    "p1_recent_winrate",
    "p2_recent_winrate",
    "form_diff",
    "p1_short_form",
    "p2_short_form",
    "short_form_diff",
    # overall career win rates
    "p1_career_winrate",
    "p2_career_winrate",
    "career_winrate_diff",
    # match context encodings
    "surface_encoded",
    "round_encoded",
    "tourney_level_encoded",
    # age features
    "age_diff",
    "p1_age",
    # height difference
    "height_diff",
    # historical serve stats computed from prior matches only
    "hist_ace_rate_diff",
    "hist_df_rate_diff",
    "hist_first_in_diff",
    "hist_first_won_diff",
    "hist_second_won_diff",
    "hist_bp_saved_diff",
    "p1_hist_1stW",
    "p2_hist_1stW",
    # interaction features between rank, form, h2h and surface
    "rank_x_surface",
    "form_x_surface",
    "h2h_x_surface",
    # elo ratings both overall and surface-specific
    "p1_elo",
    "p2_elo",
    "elo_diff",
    "elo_win_prob_p1",
    "p1_elo_surf",
    "p2_elo_surf",
    "elo_surf_diff",
    "elo_surf_win_prob_p1",
]

# ordinal encodings for categorical match attributes
SURFACE_MAP = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}
ROUND_MAP   = {"R128": 0, "R64": 1, "R32": 2, "R16": 3, "QF": 4, "SF": 5, "F": 6}
LEVEL_MAP   = {"Grand Slam": 3, "Masters 1000": 2, "ATP500": 1, "ATP250": 0}


class TenniSensePreprocessor:
    """End-to-end feature engineering for ATP match prediction."""

    def __init__(self):
        self.scaler        = StandardScaler()
        self.h2h_cache     = {}
        self.surface_cache = {}
        self.form_cache    = {}
        self._fitted       = False

    def _build_elo_ratings(self, df: pd.DataFrame,
                           k: float = 32, base: float = 1500) -> pd.DataFrame:
        """
        Compute per-match overall and surface-specific elo ratings.
        Only prior matches are used so there is no data leakage.
        Returns df with added elo columns for winner and loser.
        """
        df = df.sort_values("tourney_date").copy()
        # separate dicts for overall and surface-specific ratings
        elo_overall: dict = {}
        elo_surface: dict = {}

        w_elo_pre, l_elo_pre = [], []
        w_elo_surf_pre, l_elo_surf_pre = [], []
        w_elo_prob = []
        w_elo_surf_prob = []

        for _, row in df.iterrows():
            w = row["winner_name"]
            l = row["loser_name"]
            s = row["surface"]

            r_w  = elo_overall.get(w, base)
            r_l  = elo_overall.get(l, base)
            rs_w = elo_surface.get((w, s), base)
            rs_l = elo_surface.get((l, s), base)

            # expected win probability using the elo formula
            exp_w_o = 1 / (1 + 10 ** ((r_l  - r_w)  / 400))
            exp_w_s = 1 / (1 + 10 ** ((rs_l - rs_w) / 400))

            w_elo_pre.append(r_w)
            l_elo_pre.append(r_l)
            w_elo_surf_pre.append(rs_w)
            l_elo_surf_pre.append(rs_l)
            w_elo_prob.append(exp_w_o)
            w_elo_surf_prob.append(exp_w_s)

            # update overall elo after the match
            elo_overall[w] = r_w + k * (1 - exp_w_o)
            elo_overall[l] = r_l + k * (0 - (1 - exp_w_o))

            # update surface elo with a higher k so it converges faster
            ks = k * 1.5
            elo_surface[(w, s)] = rs_w + ks * (1 - exp_w_s)
            elo_surface[(l, s)] = rs_l + ks * (0 - (1 - exp_w_s))

        df["winner_elo_pre"]      = w_elo_pre
        df["loser_elo_pre"]       = l_elo_pre
        df["winner_elo_surf_pre"] = w_elo_surf_pre
        df["loser_elo_surf_pre"]  = l_elo_surf_pre
        df["elo_win_prob"]        = w_elo_prob
        df["elo_surf_win_prob"]   = w_elo_surf_prob
        return df

    def _build_career_stats(self, df: pd.DataFrame) -> dict:
        """Compute overall career win rate for each player using all available matches."""
        df = df.sort_values("tourney_date").copy()
        career: dict = {}
        for _, row in df.iterrows():
            w, l = row["winner_name"], row["loser_name"]
            for p, won in [(w, 1), (l, 0)]:
                if p not in career:
                    career[p] = {"wins": 0, "total": 0}
                career[p]["total"] += 1
                career[p]["wins"]  += won
        # return a simple win rate per player
        return {p: v["wins"] / max(1, v["total"]) for p, v in career.items()}

    def _build_rolling_stats(self, df: pd.DataFrame, window: int = 15) -> pd.DataFrame:
        """
        Compute rolling win rates per player over the last window matches.
        Both an overall rate and a surface-specific rate are computed.
        """
        df = df.sort_values("tourney_date").copy()
        df["match_date_dt"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d")

        # reshape into a long per-player format
        winners = df[["match_date_dt", "winner_name", "surface"]].copy()
        winners["player"] = winners["winner_name"]
        winners["won"]    = 1
        winners["surf"]   = winners["surface"]

        losers = df[["match_date_dt", "loser_name", "surface"]].copy()
        losers["player"]  = losers["loser_name"]
        losers["won"]     = 0
        losers["surf"]    = losers["surface"]

        long = pd.concat([
            winners[["match_date_dt", "player", "won", "surf"]],
            losers[ ["match_date_dt", "player", "won", "surf"]]
        ]).sort_values("match_date_dt")

        # rolling overall win rate using a shift so current match is not included
        long["rolling_winrate"] = long.groupby("player")["won"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=3).mean()
        )

        # rolling surface-specific win rate
        long["rolling_surf_winrate"] = long.groupby(["player", "surf"])["won"].transform(
            lambda x: x.shift(1).rolling(window, min_periods=2).mean()
        )

        long["rolling_winrate"]      = long["rolling_winrate"].fillna(0.50)
        long["rolling_surf_winrate"] = long["rolling_surf_winrate"].fillna(0.50)

        # short window form using only the last 5 matches
        long["rolling_short_winrate"] = long.groupby("player")["won"].transform(
            lambda x: x.shift(1).rolling(5, min_periods=2).mean()
        ).fillna(0.50)

        return long

    def _build_rolling_serve_stats(self, df: pd.DataFrame, window: int = 15) -> pd.DataFrame:
        """
        Compute rolling average serve statistics per player from prior matches.
        These are legitimate pre-match predictors since historical serve stats are public.
        """
        df = df.sort_values("tourney_date").copy()
        df["match_date_dt"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d")

        # build one row per player per match with their serve stats
        serve_rows = []
        for _, row in df.iterrows():
            for role, prefix in [("winner_name", "w_"), ("loser_name", "l_")]:
                p    = row[role]
                svpt = max(1, float(row.get(f"{prefix}svpt", 80) or 80))
                serve_rows.append({
                    "player":         p,
                    "match_date_dt":  row["match_date_dt"],
                    "ace_rate":       float(row.get(f"{prefix}ace", 0) or 0) / svpt,
                    "df_rate":        float(row.get(f"{prefix}df",  0) or 0) / svpt,
                    "first_in_pct":   float(row.get(f"{prefix}1stIn",  63) or 63) / 100,
                    "first_won_pct":  float(row.get(f"{prefix}1stWon", 72) or 72) / 100,
                    "second_won_pct": float(row.get(f"{prefix}2ndWon", 52) or 52) / 100,
                    "bp_saved_rate":  (float(row.get(f"{prefix}bpSaved", 2) or 2) /
                                       max(1, float(row.get(f"{prefix}bpFaced", 3) or 3))),
                })

        serve_df  = pd.DataFrame(serve_rows).sort_values("match_date_dt")
        stat_cols = ["ace_rate", "df_rate", "first_in_pct",
                     "first_won_pct", "second_won_pct", "bp_saved_rate"]

        for col in stat_cols:
            serve_df[f"rolling_{col}"] = serve_df.groupby("player")[col].transform(
                lambda x: x.shift(1).rolling(window, min_periods=3).mean()
            )
            # fill missing values with the global median as a sensible prior
            global_med = serve_df[col].median()
            serve_df[f"rolling_{col}"] = serve_df[f"rolling_{col}"].fillna(global_med)

        return serve_df.set_index(["player", "match_date_dt"])

    def _build_h2h(self, df: pd.DataFrame) -> dict:
        """
        Build a head-to-head win-rate dictionary from historical matches.
        Keys are sorted (player_a, player_b) tuples mapping to per-player win rates.
        """
        h2h: dict = {}
        for _, row in df.sort_values("tourney_date").iterrows():
            w, l = row["winner_name"], row["loser_name"]
            key  = tuple(sorted([w, l]))
            if key not in h2h:
                h2h[key] = {"wins": {key[0]: 0, key[1]: 0}}
            h2h[key]["wins"][w] += 1

        h2h_rates = {}
        for key, val in h2h.items():
            total = sum(val["wins"].values())
            if total == 0:
                h2h_rates[key] = {key[0]: 0.5, key[1]: 0.5}
            else:
                h2h_rates[key] = {p: v / total for p, v in val["wins"].items()}
        return h2h_rates

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Given the raw matches dataframe, return a feature matrix X
        and a binary target y where 1 means the higher-ranked player won.
        """
        print("[Preprocessor] Building rolling stats ...")
        rolling = self._build_rolling_stats(df)

        # index the rolling stats dataframe by (player, date) for fast lookup
        rolling_idx = rolling.set_index(["player", "match_date_dt"])

        print("[Preprocessor] Building H2H cache ...")
        h2h = self._build_h2h(df)

        print("[Preprocessor] Building career stats ...")
        career_stats = self._build_career_stats(df)

        print("[Preprocessor] Computing Elo ratings ...")
        df = self._build_elo_ratings(df)

        print("[Preprocessor] Building rolling serve stats ...")
        serve_idx = self._build_rolling_serve_stats(df)

        print("[Preprocessor] Engineering match features ...")
        df = df.copy()
        df["match_date_dt"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d")

        features = []
        targets  = []

        for _, row in df.iterrows():
            surface = row["surface"]
            dt      = row["match_date_dt"]

            # assign p1 as the better-ranked (lower rank number) player
            # this frames the task as predicting whether the favourite wins
            w_rank_raw = float(row.get("winner_rank", 50) or 50)
            l_rank_raw = float(row.get("loser_rank",  50) or 50)

            if w_rank_raw <= l_rank_raw:
                # winner is the higher-ranked player so p1 = winner
                p1_name = row["winner_name"]
                p2_name = row["loser_name"]
                p1_won  = True
                flip    = False
            else:
                # loser is the higher-ranked player so p1 = loser (upset case)
                p1_name = row["loser_name"]
                p2_name = row["winner_name"]
                p1_won  = False
                flip    = True

            def pref(col_w, col_l):
                # return (p1_val, p2_val) accounting for which player is p1
                w_val = row.get(col_w, None)
                l_val = row.get(col_l, None)
                return (w_val, l_val) if not flip else (l_val, w_val)

            # ranking features
            p1_rank_raw, p2_rank_raw = pref("winner_rank", "loser_rank")
            p1_rank = max(1, float(p1_rank_raw or 50))
            p2_rank = max(1, float(p2_rank_raw or 50))

            p1_pts_raw, p2_pts_raw = pref("winner_rank_points", "loser_rank_points")
            p1_pts = float(p1_pts_raw or 0)
            p2_pts = float(p2_pts_raw or 0)

            rank_diff     = p1_rank - p2_rank
            rank_ratio    = p1_rank / p2_rank
            rank_pts_diff = p1_pts  - p2_pts

            def get_rolling(player, col):
                # retrieve the most recent rolling value before the current match date
                try:
                    vals = rolling_idx.loc[(player, slice(None)), col]
                    vals = vals[vals.index.get_level_values(1) < dt]
                    return float(vals.iloc[-1]) if len(vals) else 0.50
                except Exception:
                    return 0.50

            def get_serve_stat(player, col, default=0.0):
                # retrieve the most recent rolling serve stat before the current match date
                try:
                    vals = serve_idx.loc[(player, slice(None)), col]
                    vals = vals[vals.index.get_level_values(1) < dt]
                    return float(vals.iloc[-1]) if len(vals) else default
                except Exception:
                    return default

            # rolling win rate features for both players
            p1_winrate       = get_rolling(p1_name, "rolling_winrate")
            p2_winrate       = get_rolling(p2_name, "rolling_winrate")
            p1_surf_winrate  = get_rolling(p1_name, "rolling_surf_winrate")
            p2_surf_winrate  = get_rolling(p2_name, "rolling_surf_winrate")
            p1_short_winrate = get_rolling(p1_name, "rolling_short_winrate")
            p2_short_winrate = get_rolling(p2_name, "rolling_short_winrate")

            # overall career win rates
            p1_career = career_stats.get(p1_name, 0.50)
            p2_career = career_stats.get(p2_name, 0.50)

            # head-to-head win rate for p1 against p2
            key    = tuple(sorted([p1_name, p2_name]))
            h2h_wr = h2h[key].get(p1_name, 0.5) if key in h2h else 0.5

            # age and height differences
            p1_age_raw, p2_age_raw = pref("winner_age", "loser_age")
            p1_ht_raw,  p2_ht_raw  = pref("winner_ht",  "loser_ht")
            age_diff    = float(p1_age_raw or 26) - float(p2_age_raw or 26)
            height_diff = float(p1_ht_raw  or 188) - float(p2_ht_raw  or 188)

            def _safe(v, d):
                return float(v or d)

            p1_svpt_c, p2_svpt_c = pref("w_svpt", "l_svpt")
            p1_svpt = max(1, _safe(p1_svpt_c, 80))
            p2_svpt = max(1, _safe(p2_svpt_c, 80))

            # encode surface, round, and tournament level as integers
            surf_enc  = SURFACE_MAP.get(surface, 0)
            round_enc = ROUND_MAP.get(row.get("round", "R32"), 2)
            level_enc = LEVEL_MAP.get(row.get("tourney_level", "ATP250"), 0)

            p1_age = float((pref("winner_age", "loser_age"))[0] or 26)

            # rolling historical serve stats computed from prior matches only
            p1_hist_ace  = get_serve_stat(p1_name, "rolling_ace_rate",   0.075)
            p2_hist_ace  = get_serve_stat(p2_name, "rolling_ace_rate",   0.075)
            p1_hist_df   = get_serve_stat(p1_name, "rolling_df_rate",    0.033)
            p2_hist_df   = get_serve_stat(p2_name, "rolling_df_rate",    0.033)
            p1_hist_1st  = get_serve_stat(p1_name, "rolling_first_in_pct",   0.63)
            p2_hist_1st  = get_serve_stat(p2_name, "rolling_first_in_pct",   0.63)
            p1_hist_1stW = get_serve_stat(p1_name, "rolling_first_won_pct",  0.72)
            p2_hist_1stW = get_serve_stat(p2_name, "rolling_first_won_pct",  0.72)
            p1_hist_2ndW = get_serve_stat(p1_name, "rolling_second_won_pct", 0.52)
            p2_hist_2ndW = get_serve_stat(p2_name, "rolling_second_won_pct", 0.52)
            p1_hist_bp   = get_serve_stat(p1_name, "rolling_bp_saved_rate",  0.63)
            p2_hist_bp   = get_serve_stat(p2_name, "rolling_bp_saved_rate",  0.63)

            feat = [
                rank_diff,
                rank_ratio,
                rank_pts_diff,
                np.log1p(p1_rank),
                np.log1p(p2_rank),
                p1_surf_winrate,
                p2_surf_winrate,
                p1_surf_winrate - p2_surf_winrate,
                h2h_wr,
                p1_winrate,
                p2_winrate,
                p1_winrate - p2_winrate,
                p1_short_winrate,
                p2_short_winrate,
                p1_short_winrate - p2_short_winrate,
                p1_career,
                p2_career,
                p1_career - p2_career,
                surf_enc,
                round_enc,
                level_enc,
                age_diff,
                p1_age,
                height_diff,
                # historical serve stat differences
                p1_hist_ace  - p2_hist_ace,
                p1_hist_df   - p2_hist_df,
                p1_hist_1st  - p2_hist_1st,
                p1_hist_1stW - p2_hist_1stW,
                p1_hist_2ndW - p2_hist_2ndW,
                p1_hist_bp   - p2_hist_bp,
                p1_hist_1stW,
                p2_hist_1stW,
                # interaction terms between ranking, form and surface
                rank_diff * surf_enc,
                (p1_winrate - p2_winrate) * surf_enc,
                h2h_wr * surf_enc,
                # elo ratings remapped to p1/p2 perspective
                *(
                    [row["winner_elo_pre"], row["loser_elo_pre"],
                     row["winner_elo_pre"] - row["loser_elo_pre"],
                     row["elo_win_prob"],
                     row["winner_elo_surf_pre"], row["loser_elo_surf_pre"],
                     row["winner_elo_surf_pre"] - row["loser_elo_surf_pre"],
                     row["elo_surf_win_prob"]]
                    if not flip else
                    [row["loser_elo_pre"], row["winner_elo_pre"],
                     row["loser_elo_pre"] - row["winner_elo_pre"],
                     1 - row["elo_win_prob"],
                     row["loser_elo_surf_pre"], row["winner_elo_surf_pre"],
                     row["loser_elo_surf_pre"] - row["winner_elo_surf_pre"],
                     1 - row["elo_surf_win_prob"]]
                ),
            ]

            # label is 1 if p1 (the higher-ranked player) won, 0 if there was an upset
            target = 1 if p1_won else 0

            features.append(feat)
            targets.append(target)

        X = pd.DataFrame(features, columns=MATCH_FEATURES)
        y = pd.Series(targets, name="label")

        # remove any rows that still contain nan values
        mask = X.notna().all(axis=1)
        X, y = X[mask], y[mask]

        print(f"[Preprocessor] Feature matrix: {X.shape}  |  Label balance: {y.mean():.2%} positive")
        return X, y

    def fit_transform(self, X: pd.DataFrame):
        # fit the scaler on training data and return scaled array
        X_arr        = self.scaler.fit_transform(X)
        self._fitted = True
        return X_arr

    def transform(self, X: pd.DataFrame):
        # apply already-fitted scaler to new data
        if not self._fitted:
            raise RuntimeError("Call fit_transform first.")
        return self.scaler.transform(X)

    def train_test_split(self, X, y, test_size=0.20, random_state=42):
        return train_test_split(X, y, test_size=test_size,
                                random_state=random_state, stratify=y)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[Preprocessor] Saved to {path}")

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)
