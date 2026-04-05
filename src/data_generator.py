"""
TenniSense AI - ATP Match Data Generator
Generates realistic multi-season tennis match data following
the Jeff Sackmann ATP match data schema.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

# reproducibility seed
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# player pool with base skill, preferred surface, and nationality
PLAYERS = [
    # (name, base_skill [0-1], preferred_surface, nationality)
    ("Novak Djokovic",   0.97, "Hard",  "SRB"),
    ("Rafael Nadal",     0.96, "Clay",  "ESP"),
    ("Roger Federer",    0.95, "Grass", "SUI"),
    ("Carlos Alcaraz",   0.93, "Clay",  "ESP"),
    ("Jannik Sinner",    0.92, "Hard",  "ITA"),
    ("Daniil Medvedev",  0.91, "Hard",  "RUS"),
    ("Alexander Zverev", 0.90, "Hard",  "GER"),
    ("Stefanos Tsitsipas",0.89,"Clay",  "GRE"),
    ("Casper Ruud",      0.87, "Clay",  "NOR"),
    ("Andrey Rublev",    0.86, "Hard",  "RUS"),
    ("Holger Rune",      0.85, "Clay",  "DEN"),
    ("Taylor Fritz",     0.84, "Hard",  "USA"),
    ("Felix Auger-Aliassime", 0.83, "Hard", "CAN"),
    ("Hubert Hurkacz",   0.82, "Grass", "POL"),
    ("Tommy Paul",       0.81, "Hard",  "USA"),
    ("Ben Shelton",      0.80, "Hard",  "USA"),
    ("Frances Tiafoe",   0.79, "Hard",  "USA"),
    ("Lorenzo Musetti",  0.78, "Clay",  "ITA"),
    ("Nicolas Jarry",    0.77, "Clay",  "CHI"),
    ("Alejandro Davidovich Fokina", 0.76, "Clay", "ESP"),
    ("Sebastian Korda",  0.75, "Hard",  "USA"),
    ("Karen Khachanov",  0.74, "Hard",  "RUS"),
    ("Grigor Dimitrov",  0.73, "Hard",  "BUL"),
    ("Alex de Minaur",   0.72, "Hard",  "AUS"),
    ("Ugo Humbert",      0.71, "Hard",  "FRA"),
    ("Adrian Mannarino", 0.70, "Hard",  "FRA"),
    ("Dominic Thiem",    0.69, "Clay",  "AUT"),
    ("Denis Shapovalov",  0.68,"Hard",  "CAN"),
    ("Borna Coric",      0.67, "Hard",  "CRO"),
    ("Marin Cilic",      0.66, "Hard",  "CRO"),
    ("Stan Wawrinka",    0.65, "Clay",  "SUI"),
    ("Gael Monfils",     0.64, "Hard",  "FRA"),
    ("Nick Kyrgios",     0.72, "Grass", "AUS"),
    ("Matteo Berrettini", 0.80,"Grass", "ITA"),
    ("Cameron Norrie",   0.75, "Hard",  "GBR"),
    ("Diego Schwartzman",0.73, "Clay",  "ARG"),
    ("Pablo Carreno Busta",0.74,"Clay", "ESP"),
    ("Roberto Bautista Agut",0.73,"Hard","ESP"),
    ("John Isner",       0.72, "Grass", "USA"),
    ("Kevin Anderson",   0.70, "Grass", "RSA"),
    ("Milos Raonic",     0.71, "Hard",  "CAN"),
    ("Gilles Simon",     0.65, "Clay",  "FRA"),
    ("David Goffin",     0.67, "Hard",  "BEL"),
    ("Kei Nishikori",    0.69, "Hard",  "JPN"),
    ("Jo-Wilfried Tsonga",0.68,"Hard",  "FRA"),
    ("Richard Gasquet",  0.67, "Clay",  "FRA"),
    ("Feliciano Lopez",  0.62, "Grass", "ESP"),
    ("Gilles Muller",    0.61, "Grass", "LUX"),
    ("Ivo Karlovic",     0.60, "Grass", "CRO"),
    ("John Millman",     0.60, "Hard",  "AUS"),
]

# surface options and their sampling probabilities
SURFACES    = ["Hard", "Clay", "Grass", "Carpet"]
SURFACE_WEIGHTS = [0.50, 0.30, 0.15, 0.05]

# round names ordered from earliest to final
ROUNDS = ["R128","R64","R32","R16","QF","SF","F"]
ROUND_WEIGHTS = [0.25, 0.20, 0.18, 0.15, 0.10, 0.07, 0.05]

# tournaments grouped by surface
TOURNAMENTS = {
    "Hard":  ["Australian Open","US Open","Indian Wells","Miami Open","Canadian Open","Cincinnati Masters","Paris Masters","Halle Open","Queen's Club"],
    "Clay":  ["Roland Garros","Monte Carlo","Barcelona Open","Madrid Open","Italian Open","Hamburg Open","Geneva Open","Lyon Open"],
    "Grass": ["Wimbledon","Queen's Club","Halle Open","Newport","Stuttgart","Eastbourne"],
    "Carpet":["Paris Indoors","Vienna Open"],
}

# tournament prestige levels used for feature encoding
TOURNEY_LEVELS = {
    "Australian Open": "Grand Slam",    "Roland Garros": "Grand Slam",
    "Wimbledon": "Grand Slam",          "US Open": "Grand Slam",
    "Indian Wells": "Masters 1000",     "Miami Open": "Masters 1000",
    "Canadian Open": "Masters 1000",    "Cincinnati Masters": "Masters 1000",
    "Paris Masters": "Masters 1000",    "Madrid Open": "Masters 1000",
    "Italian Open": "Masters 1000",     "Monte Carlo": "Masters 1000",
}


def _surface_bonus(player_row, surface):
    """Small bonus if surface matches player preference."""
    return 0.04 if player_row["preferred_surface"] == surface else 0.0


def _rank_bonus(rank):
    """Convert ranking to a skill modifier."""
    return max(0, 0.05 * (1 - rank / 50))


def _simulate_match(p1, p2, surface):
    """
    Simulate a match outcome. Returns (winner_idx 0/1, score_str, stats_dict).
    """
    s1 = p1["skill"] + _surface_bonus(p1, surface) + _rank_bonus(p1["rank"])
    s2 = p2["skill"] + _surface_bonus(p2, surface) + _rank_bonus(p2["rank"])

    # add noise so upsets can happen while skill gap still dominates
    noise = np.random.normal(0, 0.025)
    s1_eff = np.clip(s1 + noise, 0.25, 1.0)
    s2_eff = np.clip(s2,         0.25, 1.0)

    # cubic scaling amplifies skill differences so rank 1 vs rank 50 gives roughly 80% win prob
    win_prob_p1 = s1_eff**3 / (s1_eff**3 + s2_eff**3)
    winner = 0 if np.random.rand() < win_prob_p1 else 1

    # simulate basic per-match serve statistics
    def _ace_rate(skill, surf):
        base = {"Hard": 6, "Grass": 10, "Clay": 4, "Carpet": 7}[surf]
        return max(0, int(np.random.normal(base * skill, 2)))

    def _df_rate(skill, surf):
        base = {"Hard": 3, "Grass": 2, "Clay": 4, "Carpet": 3}[surf]
        return max(0, int(np.random.normal(base * (1 - skill * 0.5), 1)))

    p1_aces = _ace_rate(s1_eff, surface)
    p2_aces = _ace_rate(s2_eff, surface)
    p1_dfs  = _df_rate(s1_eff, surface)
    p2_dfs  = _df_rate(s2_eff, surface)

    p1_1stIn  = int(np.random.normal(63, 5))   # first serve in percentage
    p2_1stIn  = int(np.random.normal(63, 5))
    p1_1stWon = int(np.random.normal(72, 4))
    p2_1stWon = int(np.random.normal(72, 4))
    p1_2ndWon = int(np.random.normal(52, 5))
    p2_2ndWon = int(np.random.normal(52, 5))

    p1_svGms  = int(np.random.normal(12, 2))
    p2_svGms  = int(np.random.normal(12, 2))

    p1_bpSaved = int(np.random.normal(0.6 * 3, 1))
    p2_bpSaved = int(np.random.normal(0.6 * 3, 1))
    p1_bpFaced = p1_bpSaved + int(np.random.normal(1, 0.5))
    p2_bpFaced = p2_bpSaved + int(np.random.normal(1, 0.5))

    # generate a simple set score string
    sets_p1 = sets_p2 = 0
    score_parts = []
    best_of = 5 if surface == "Grass" and np.random.rand() < 0.3 else 3
    sets_to_win = best_of // 2 + 1

    while sets_p1 < sets_to_win and sets_p2 < sets_to_win:
        if np.random.rand() < win_prob_p1:
            g1 = 6
            g2 = np.random.choice([0, 1, 2, 3, 4, 7], p=[0.05,0.05,0.1,0.15,0.35,0.3])
        else:
            g2 = 6
            g1 = np.random.choice([0, 1, 2, 3, 4, 7], p=[0.05,0.05,0.1,0.15,0.35,0.3])
        if g1 > g2:
            sets_p1 += 1
        else:
            sets_p2 += 1
        score_parts.append(f"{g1}-{g2}")

    score = " ".join(score_parts)

    # assign stats to winner and loser columns
    stats = dict(
        w_ace=p1_aces if winner == 0 else p2_aces,
        w_df=p1_dfs   if winner == 0 else p2_dfs,
        w_svpt=p1_svGms*8 if winner == 0 else p2_svGms*8,
        w_1stIn=p1_1stIn  if winner == 0 else p2_1stIn,
        w_1stWon=p1_1stWon if winner == 0 else p2_1stWon,
        w_2ndWon=p1_2ndWon if winner == 0 else p2_2ndWon,
        w_SvGms=p1_svGms  if winner == 0 else p2_svGms,
        w_bpSaved=p1_bpSaved if winner == 0 else p2_bpSaved,
        w_bpFaced=p1_bpFaced if winner == 0 else p2_bpFaced,
        l_ace=p2_aces if winner == 0 else p1_aces,
        l_df=p2_dfs   if winner == 0 else p1_dfs,
        l_svpt=p2_svGms*8 if winner == 0 else p1_svGms*8,
        l_1stIn=p2_1stIn  if winner == 0 else p1_1stIn,
        l_1stWon=p2_1stWon if winner == 0 else p1_1stWon,
        l_2ndWon=p2_2ndWon if winner == 0 else p1_2ndWon,
        l_SvGms=p2_svGms  if winner == 0 else p1_svGms,
        l_bpSaved=p2_bpSaved if winner == 0 else p1_bpSaved,
        l_bpFaced=p2_bpFaced if winner == 0 else p1_bpFaced,
    )
    return winner, score, stats


def generate_dataset(n_seasons: int = 6, matches_per_season: int = 1200,
                     save_path: str = None) -> pd.DataFrame:
    """
    Generate a realistic multi-season ATP match dataset.

    Parameters
    ----------
    n_seasons : int
        Number of seasons to simulate.
    matches_per_season : int
        Approximate number of matches per season.
    save_path : str, optional
        If given, saves the CSV to this path.

    Returns
    -------
    pd.DataFrame
    """
    # build player dataframe with dynamic rankings
    player_df = pd.DataFrame(PLAYERS, columns=["name","skill","preferred_surface","ioc"])
    player_df["rank"] = player_df["skill"].rank(ascending=False).astype(int)

    records = []
    start_year = 2018

    for season_idx in range(n_seasons):
        year = start_year + season_idx

        # drift skills slightly each season to simulate career arcs
        player_df["skill"] = player_df["skill"].apply(
            lambda s: np.clip(s + np.random.normal(0, 0.01), 0.40, 0.99)
        )
        player_df["rank"] = player_df["skill"].rank(ascending=False).astype(int)

        # reset year-to-date tracking counters
        player_df["ytd_wins"] = 0
        player_df["ytd_matches"] = 0

        n_matches = int(np.random.normal(matches_per_season, 50))

        for _ in range(n_matches):
            # pick a surface for this match
            surface = np.random.choice(SURFACES, p=SURFACE_WEIGHTS)

            # pick a tournament and its prestige level
            tourney_name = random.choice(TOURNAMENTS[surface])
            level = TOURNEY_LEVELS.get(tourney_name, "ATP250")

            # pick the round
            rnd = np.random.choice(ROUNDS, p=ROUND_WEIGHTS)

            # bias player pool toward top players in later rounds
            round_idx = ROUNDS.index(rnd)
            top_n = max(4, len(player_df) - round_idx * 5)
            eligible = player_df.nsmallest(top_n, "rank")

            if len(eligible) < 2:
                eligible = player_df

            p1_idx, p2_idx = np.random.choice(eligible.index, size=2, replace=False)
            p1 = eligible.loc[p1_idx]
            p2 = eligible.loc[p2_idx]

            winner_side, score, stats = _simulate_match(p1, p2, surface)

            winner = p1 if winner_side == 0 else p2
            loser  = p2 if winner_side == 0 else p1

            # spread matches across the calendar year
            day_of_year = np.random.randint(1, 365)
            match_date  = datetime(year, 1, 1) + timedelta(days=day_of_year)

            # update year-to-date win and match counters
            player_df.at[winner.name, "ytd_wins"]    = player_df.at[winner.name, "ytd_wins"] + 1
            player_df.at[winner.name, "ytd_matches"]  = player_df.at[winner.name, "ytd_matches"] + 1
            player_df.at[loser.name,  "ytd_matches"]  = player_df.at[loser.name, "ytd_matches"] + 1

            row = {
                # tournament info
                "tourney_id":     f"{year}-{tourney_name[:3].upper()}",
                "tourney_name":   tourney_name,
                "surface":        surface,
                "draw_size":      128,
                "tourney_level":  level,
                "tourney_date":   match_date.strftime("%Y%m%d"),
                "match_num":      len(records) + 1,
                # winner info
                "winner_id":      1000 + int(p1_idx) if winner_side == 0 else 1000 + int(p2_idx),
                "winner_seed":    winner["rank"],
                "winner_name":    winner["name"],
                "winner_hand":    np.random.choice(["R","L"], p=[0.87,0.13]),
                "winner_ht":      int(np.random.normal(188, 6)),
                "winner_ioc":     winner["ioc"],
                "winner_age":     round(np.random.normal(26, 3), 1),
                "winner_rank":    winner["rank"],
                "winner_rank_points": int(5000 / winner["rank"]),
                # loser info
                "loser_id":       1000 + int(p2_idx) if winner_side == 0 else 1000 + int(p1_idx),
                "loser_seed":     loser["rank"],
                "loser_name":     loser["name"],
                "loser_hand":     np.random.choice(["R","L"], p=[0.87,0.13]),
                "loser_ht":       int(np.random.normal(188, 6)),
                "loser_ioc":      loser["ioc"],
                "loser_age":      round(np.random.normal(26, 3), 1),
                "loser_rank":     loser["rank"],
                "loser_rank_points": int(5000 / loser["rank"]),
                # match info
                "score":          score,
                "best_of":        5 if level == "Grand Slam" else 3,
                "round":          rnd,
                "minutes":        int(np.random.normal(100, 25)),
                **stats,
                # season year
                "year":           year,
            }
            records.append(row)

    df = pd.DataFrame(records)
    df = df.sort_values("tourney_date").reset_index(drop=True)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"[DataGenerator] Saved {len(df):,} matches to {save_path}")

    print(f"[DataGenerator] Generated {len(df):,} matches across {n_seasons} seasons "
          f"({df['year'].min()}-{df['year'].max()})")
    return df


if __name__ == "__main__":
    df = generate_dataset(save_path="../data/atp_matches.csv")
    print(df.head())
