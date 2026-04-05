"""
TenniSense AI - Player Improvement Recommendation System
Analyses player-specific weaknesses and generates personalised insights.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

# theme (matches visualisation.py)
BG, PANEL, GRID = "#0D1117", "#161B22", "#1C2333"
TEXT, MUTED     = "#E6EDF3", "#8B949E"
GREEN, RED      = "#3FB950", "#F85149"
ORANGE, ACCENT  = "#E3B341", "#58A6FF"
PURPLE          = "#BC8CFF"

SURFACE_COLOURS = {
    "Hard":   "#2E86AB",
    "Clay":   "#C1440E",
    "Grass":  "#3A7D44",
    "Carpet": "#9B5094",
}


@dataclass
class PlayerProfile:
    name: str
    wins: int             = 0
    losses: int           = 0
    surfaces: Dict        = field(default_factory=dict)
    avg_aces: float       = 0.0
    avg_dfs: float        = 0.0
    avg_1stIn: float      = 0.0
    avg_1stWon: float     = 0.0
    avg_2ndWon: float     = 0.0
    avg_bpSaved: float    = 0.0
    avg_rank: float       = 50.0
    peak_rank: int        = 50
    h2h_records: Dict     = field(default_factory=dict)   # opponent → (w,l)
    yearly_wr: Dict       = field(default_factory=dict)   # year → win_rate
    recommendations: List = field(default_factory=list)


class RecommendationEngine:
    """
    Analyses a player's historical match data and generates
    personalised improvement recommendations.
    """

    BENCHMARK = {
        # elite atp average benchmarks
        "1stIn":    63.0,
        "1stWon":   74.0,
        "2ndWon":   54.0,
        "bpSaved":  65.0,
        "ace_per_match": 7.5,
        "df_per_match":  3.0,
    }

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.profiles: Dict[str, PlayerProfile] = {}
        self._build_profiles()

    # profile building
    def _build_profiles(self):
        """Build comprehensive player profiles from match history."""
        all_players = set(self.df["winner_name"]) | set(self.df["loser_name"])

        for player in all_players:
            wins_df  = self.df[self.df["winner_name"] == player]
            loss_df  = self.df[self.df["loser_name"]  == player]
            all_df   = pd.concat([wins_df, loss_df])

            if len(all_df) < 10:
                continue

            profile = PlayerProfile(name=player)
            profile.wins   = len(wins_df)
            profile.losses = len(loss_df)

            # surface breakdown
            for surf in self.df["surface"].unique():
                w = (wins_df["surface"] == surf).sum()
                t = (all_df["surface"]  == surf).sum()
                if t >= 3:
                    profile.surfaces[surf] = {
                        "wins": int(w), "total": int(t),
                        "win_rate": round(w/t, 3)
                    }

            # serve stats — from winner stats when player won, loser when lost
            def _stat(col_w, col_l, agg="mean"):
                vals = pd.concat([
                    wins_df[col_w].dropna(),
                    loss_df[col_l].dropna()
                ])
                return float(vals.mean()) if len(vals) else 0.0

            profile.avg_aces   = _stat("w_ace",    "l_ace")
            profile.avg_dfs    = _stat("w_df",     "l_df")
            profile.avg_1stIn  = _stat("w_1stIn",  "l_1stIn")
            profile.avg_1stWon = _stat("w_1stWon", "l_1stWon")
            profile.avg_2ndWon = _stat("w_2ndWon", "l_2ndWon")

            bps_w = wins_df["w_bpSaved"].dropna()
            bpf_w = wins_df["w_bpFaced"].clip(1).dropna()
            bps_l = loss_df["l_bpSaved"].dropna()
            bpf_l = loss_df["l_bpFaced"].clip(1).dropna()
            bp_rate = pd.concat([bps_w / bpf_w, bps_l / bpf_l])
            profile.avg_bpSaved = float(bp_rate.mean() * 100) if len(bp_rate) else 60.0

            profile.avg_rank  = float(wins_df["winner_rank"].mean()) if len(wins_df) else 50.0
            profile.peak_rank = int(all_df["winner_rank"].min()) if len(wins_df) else 50

            # yearly win rate
            for yr, grp in all_df.groupby("year"):
                yr_wins = (grp["winner_name"] == player).sum()
                profile.yearly_wr[int(yr)] = round(yr_wins / len(grp), 3)

            # h2h against top opponents
            for opp in all_players:
                if opp == player:
                    continue
                h2h_w = ((wins_df["loser_name"] == opp)).sum()
                h2h_l = ((loss_df["winner_name"] == opp)).sum()
                if h2h_w + h2h_l >= 2:
                    profile.h2h_records[opp] = (int(h2h_w), int(h2h_l))

            self.profiles[player] = profile

    # recommendation generation
    def generate_recommendations(self, player_name: str) -> PlayerProfile:
        """
        Analyse a player's stats vs benchmarks and produce
        prioritised improvement recommendations.
        """
        if player_name not in self.profiles:
            raise ValueError(f"Player '{player_name}' not found in dataset. "
                             f"Min 10 matches required.")

        profile = self.profiles[player_name]
        recs    = []
        bench   = self.BENCHMARK

        wr = profile.wins / max(1, profile.wins + profile.losses)

        # first serve in percentage
        gap_1stIn = bench["1stIn"] - profile.avg_1stIn
        if gap_1stIn > 4:
            recs.append({
                "priority": "HIGH" if gap_1stIn > 8 else "MEDIUM",
                "category": "Serve Consistency",
                "metric":   f"1st Serve In: {profile.avg_1stIn:.1f}% (benchmark {bench['1stIn']}%)",
                "gap":      round(gap_1stIn, 1),
                "advice":   "Focus on higher toss consistency and reducing service motion complexity. "
                            "Target 65%+ first serve percentage to reduce pressure on second serve.",
                "drill":    "Serve-consistency drills: 50 serves per session targeting the T and body, "
                            "tracking % in for immediate feedback."
            })

        # first serve won %
        gap_1stWon = bench["1stWon"] - profile.avg_1stWon
        if gap_1stWon > 3:
            recs.append({
                "priority": "HIGH" if gap_1stWon > 6 else "MEDIUM",
                "category": "Serve Effectiveness",
                "metric":   f"1st Serve Won: {profile.avg_1stWon:.1f}% (benchmark {bench['1stWon']}%)",
                "gap":      round(gap_1stWon, 1),
                "advice":   "Work on serve placement variety — more T serves and body serves "
                            "to neutralise return position. Add kick serves to keep returners off-balance.",
                "drill":    "Serve + 1 patterns: practice serve-forehand and serve-backhand "
                            "combinations to win free points."
            })

        # second serve won %
        gap_2ndWon = bench["2ndWon"] - profile.avg_2ndWon
        if gap_2ndWon > 4:
            recs.append({
                "priority": "HIGH",
                "category": "Second Serve",
                "metric":   f"2nd Serve Won: {profile.avg_2ndWon:.1f}% (benchmark {bench['2ndWon']}%)",
                "gap":      round(gap_2ndWon, 1),
                "advice":   "Develop a reliable kick/slice second serve that pushes returner wide. "
                            "Reduce double faults through consistent ball toss and reduced arm tension.",
                "drill":    "Second serve pressure sessions: simulate break-point situations, "
                            "100 second serves under simulated pressure."
            })

        # break point save rate
        gap_bp = bench["bpSaved"] - profile.avg_bpSaved
        if gap_bp > 5:
            recs.append({
                "priority": "HIGH" if gap_bp > 10 else "MEDIUM",
                "category": "Mental Resilience & Break Point Defense",
                "metric":   f"BP Saved: {profile.avg_bpSaved:.1f}% (benchmark {bench['bpSaved']}%)",
                "gap":      round(gap_bp, 1),
                "advice":   "Improve break-point performance through tactical adjustments: "
                            "go for bigger first serves, mix patterns to disrupt returner reads. "
                            "Mental conditioning under pressure is critical.",
                "drill":    "Match simulation with break-point scenarios at 3-5 in a set. "
                            "Track patterns that work vs specific return types."
            })

        # double faults
        if profile.avg_dfs > bench["df_per_match"] * 1.5:
            recs.append({
                "priority": "MEDIUM",
                "category": "Double Fault Reduction",
                "metric":   f"Avg DFs: {profile.avg_dfs:.1f} (benchmark {bench['df_per_match']})",
                "gap":      round(profile.avg_dfs - bench["df_per_match"], 1),
                "advice":   "Implement a more conservative second serve target — aim for "
                            "a wider margin to the service box. Slow down pre-serve routine to reduce tension.",
                "drill":    "Second serve accuracy sessions: 200 serves per week targeting "
                            "high-margin areas with topspin."
            })

        # surface weakness
        surf_wrs = {s: v["win_rate"] for s, v in profile.surfaces.items() if v["total"] >= 5}
        if surf_wrs:
            worst_surf = min(surf_wrs, key=surf_wrs.get)
            best_surf  = max(surf_wrs, key=surf_wrs.get)
            if surf_wrs[worst_surf] < 0.45:
                recs.append({
                    "priority": "MEDIUM",
                    "category": f"Surface Adaptation ({worst_surf})",
                    "metric":   f"Win rate on {worst_surf}: {surf_wrs[worst_surf]*100:.1f}% "
                                f"vs {best_surf}: {surf_wrs[best_surf]*100:.1f}%",
                    "gap":      round((surf_wrs[best_surf] - surf_wrs[worst_surf]) * 100, 1),
                    "advice":   f"Dedicate 30% of practice blocks to {worst_surf}-specific tactics. "
                                f"On {worst_surf}, focus on {'heavy topspin and net approach' if worst_surf == 'Clay' else 'slice approach and net game' if worst_surf == 'Grass' else 'baseline consistency and depth'}.",
                    "drill":    f"2-week {worst_surf} training block: 60% of sessions on that surface "
                                f"focusing on footwork and shot selection adjustments."
                })

        # ace rate
        if profile.avg_aces < bench["ace_per_match"] * 0.5:
            recs.append({
                "priority": "LOW",
                "category": "Serve Power & Variety",
                "metric":   f"Avg Aces: {profile.avg_aces:.1f} (benchmark {bench['ace_per_match']})",
                "gap":      round(bench["ace_per_match"] - profile.avg_aces, 1),
                "advice":   "Incorporate more flat/power serves out wide and down the T. "
                            "Free-swinging serves on first serve can add 8-12 mph average.",
                "drill":    "Flat serve targeting: 3×15 serves maximum power down the T, tracking depth."
            })

        # positive reinforcement if strong
        if wr >= 0.70:
            recs.insert(0, {
                "priority": "INFO",
                "category": "Strengths",
                "metric":   f"Overall win rate: {wr*100:.1f}%",
                "gap":      0,
                "advice":   f"Elite level. Maintain serve consistency and match fitness. "
                            f"Best surface: {best_surf if surf_wrs else 'Hard'} "
                            f"({surf_wrs.get(best_surf or 'Hard', 0)*100:.1f}% win rate).",
                "drill":    "Continue match-play volume and review opponent tendencies via video analysis."
            })

        profile.recommendations = recs
        return profile

    # visualisation
    def plot_player_report(self, player_name: str, output_dir: str = "../outputs"):
        """
        Generate a personal player analytics report (4-panel figure).
        """
        profile = self.generate_recommendations(player_name)
        fig = plt.figure(figsize=(18, 12), facecolor=BG)
        fig.suptitle(f"🎾 TenniSense AI — Player Report: {player_name}",
                     color=TEXT, fontsize=16, fontweight="bold", y=0.98)

        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

        # panel 1: win rate by surface
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.set_facecolor(PANEL)
        surfs = list(profile.surfaces.keys())
        wrs   = [profile.surfaces[s]["win_rate"] for s in surfs]
        cols  = [SURFACE_COLOURS.get(s, ACCENT) for s in surfs]
        bars  = ax1.bar(surfs, [w*100 for w in wrs], color=cols, edgecolor="none", alpha=0.85)
        ax1.axhline(50, color=MUTED, lw=1, ls="--", alpha=0.6)
        for bar, val in zip(bars, wrs):
            ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                     f"{val*100:.0f}%", ha="center", color=TEXT, fontsize=9)
        ax1.set_ylim(0, 100)
        ax1.set_title("Win Rate by Surface", color=TEXT, fontsize=11, fontweight="bold")
        ax1.set_ylabel("Win %", color=MUTED); ax1.tick_params(colors=MUTED)
        ax1.grid(axis="y", alpha=0.15, color=GRID)
        for sp in ax1.spines.values(): sp.set_edgecolor(GRID)

        # panel 2: season win rate trend
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_facecolor(PANEL)
        years = sorted(profile.yearly_wr.keys())
        ywr   = [profile.yearly_wr[y]*100 for y in years]
        ax2.plot(years, ywr, color=ACCENT, lw=2.5, marker="o", ms=6)
        ax2.fill_between(years, ywr, alpha=0.15, color=ACCENT)
        ax2.axhline(50, color=MUTED, lw=1, ls="--", alpha=0.5)
        ax2.set_title("Win Rate by Season", color=TEXT, fontsize=11, fontweight="bold")
        ax2.set_ylabel("Win %", color=MUTED); ax2.set_ylim(0, 100)
        ax2.tick_params(colors=MUTED)
        ax2.grid(alpha=0.15, color=GRID)
        for sp in ax2.spines.values(): sp.set_edgecolor(GRID)

        # panel 3: serve stats vs benchmark (radar-style bar)
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.set_facecolor(PANEL)
        stat_labels = ["1st Srv In", "1st Srv Won", "2nd Srv Won", "BP Saved"]
        player_vals = [
            profile.avg_1stIn, profile.avg_1stWon,
            profile.avg_2ndWon, profile.avg_bpSaved
        ]
        bench_vals  = [63.0, 74.0, 54.0, 65.0]
        x = np.arange(len(stat_labels))
        ax3.bar(x - 0.2, player_vals, 0.35, label=player_name.split()[-1],
                color=ACCENT, alpha=0.85, edgecolor="none")
        ax3.bar(x + 0.2, bench_vals,  0.35, label="ATP Benchmark",
                color=MUTED, alpha=0.55, edgecolor="none")
        ax3.set_xticks(x); ax3.set_xticklabels(stat_labels, fontsize=8)
        ax3.set_title("Serve Stats vs ATP Benchmark", color=TEXT, fontsize=11, fontweight="bold")
        ax3.set_ylabel("%", color=MUTED)
        ax3.tick_params(colors=MUTED)
        ax3.legend(facecolor=GRID, labelcolor=TEXT, fontsize=8)
        ax3.grid(axis="y", alpha=0.15, color=GRID)
        for sp in ax3.spines.values(): sp.set_edgecolor(GRID)

        # panel 4-6: top recommendations
        priority_col = {"HIGH": RED, "MEDIUM": ORANGE, "LOW": GREEN, "INFO": ACCENT}
        for panel_idx, rec in enumerate(profile.recommendations[:3]):
            ax = fig.add_subplot(gs[1, panel_idx])
            ax.set_facecolor(PANEL)
            ax.axis("off")
            pcol = priority_col.get(rec["priority"], MUTED)

            # card border
            ax.add_patch(plt.Rectangle((0,0), 1, 1, transform=ax.transAxes,
                                        fc=GRID, ec=pcol, lw=2, clip_on=False))
            ax.text(0.05, 0.93, f"[{rec['priority']}]  {rec['category']}",
                    transform=ax.transAxes, color=pcol, fontsize=10,
                    fontweight="bold", va="top")
            ax.text(0.05, 0.82, rec["metric"],
                    transform=ax.transAxes, color=TEXT, fontsize=8.5, va="top")
            ax.text(0.05, 0.65, "Insight:", transform=ax.transAxes,
                    color=MUTED, fontsize=8, va="top", fontstyle="italic")
            ax.text(0.05, 0.58, _wrap(rec["advice"], 60),
                    transform=ax.transAxes, color=TEXT, fontsize=8, va="top")
            ax.text(0.05, 0.28, "Drill:", transform=ax.transAxes,
                    color=MUTED, fontsize=8, va="top", fontstyle="italic")
            ax.text(0.05, 0.21, _wrap(rec["drill"], 60),
                    transform=ax.transAxes, color=GREEN, fontsize=8, va="top")

        plt.tight_layout(rect=[0,0,1,0.96])
        path = os.path.join(output_dir, f"player_report_{player_name.replace(' ','_')}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
        print(f"[Recommendation] Saved player report → {path}")
        return profile, fig

    def print_recommendations(self, player_name: str):
        """Pretty-print recommendations to console."""
        profile = self.generate_recommendations(player_name)
        wr = profile.wins / max(1, profile.wins + profile.losses)
        print("\n" + "="*65)
        print(f"  TenniSense AI — Player Report: {player_name}")
        print(f"  Record: {profile.wins}W-{profile.losses}L  |  Win Rate: {wr*100:.1f}%")
        print(f"  Peak Rank: #{profile.peak_rank}")
        print("="*65)
        for i, rec in enumerate(profile.recommendations, 1):
            print(f"\n  [{rec['priority']}] {rec['category']}")
            print(f"  Stat   : {rec['metric']}")
            print(f"  Insight: {rec['advice']}")
            print(f"  Drill  : {rec['drill']}")
        print("="*65 + "\n")
        return profile


def _wrap(text: str, width: int) -> str:
    """Simple word-wrap for matplotlib text boxes."""
    words   = text.split()
    lines   = []
    current = []
    count   = 0
    for w in words:
        if count + len(w) + 1 > width:
            lines.append(" ".join(current))
            current = [w]; count = len(w)
        else:
            current.append(w); count += len(w) + 1
    if current:
        lines.append(" ".join(current))
    return "\n".join(lines)
