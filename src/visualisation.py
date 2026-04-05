"""
TenniSense AI - Data Visualisation Dashboard
Generates a comprehensive multi-panel analytics dashboard.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import os

# theme
BG      = "#0D1117"
PANEL   = "#161B22"
GRID    = "#1C2333"
TEXT    = "#E6EDF3"
MUTED   = "#8B949E"
ACCENT  = "#58A6FF"
GREEN   = "#3FB950"
RED     = "#F85149"
ORANGE  = "#E3B341"
PURPLE  = "#BC8CFF"

SURFACE_COLOURS = {
    "Hard":   "#2E86AB",
    "Clay":   "#C1440E",
    "Grass":  "#3A7D44",
    "Carpet": "#9B5094",
}


def _style_axis(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(alpha=0.15, color=GRID)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)


def build_dashboard(df: pd.DataFrame, results: dict, output_dir: str = "../outputs"):
    """
    Build a 3×3 analytics dashboard and save to output_dir.

    Panels:
      1  Matches per season (bar)
      2  Surface distribution (pie)
      3  Avg match duration by surface (bar)
      4  Top 10 players by win rate (horizontal bar)
      5  Ranking vs Win Rate scatter
      6  Ace rate distribution by surface (violin-style box)
      7  Model accuracy comparison (grouped bar)
      8  First-serve win% vs Match outcome (box)
      9  Surface win rate heatmap (top players)
    """
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(22, 18), facecolor=BG)
    fig.suptitle("⚡ TenniSense AI  —  Match Analysis Dashboard",
                 fontsize=22, fontweight="bold", color=TEXT, y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    # 1. matches per season
    ax1 = fig.add_subplot(gs[0, 0])
    season_counts = df.groupby("year").size()
    bars = ax1.bar(season_counts.index.astype(str), season_counts.values,
                   color=ACCENT, edgecolor="none", alpha=0.85)
    for bar, val in zip(bars, season_counts.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                 str(val), ha="center", va="bottom", color=TEXT, fontsize=8)
    _style_axis(ax1, "Matches per Season", "Season", "# Matches")

    # 2. surface distribution (donut)
    ax2 = fig.add_subplot(gs[0, 1])
    surf_counts = df["surface"].value_counts()
    wedge_cols  = [SURFACE_COLOURS.get(s, ACCENT) for s in surf_counts.index]
    wedges, texts, autotexts = ax2.pie(
        surf_counts.values,
        labels=surf_counts.index,
        autopct="%1.1f%%",
        colors=wedge_cols,
        startangle=90,
        wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2),
        textprops=dict(color=TEXT, fontsize=9),
    )
    for at in autotexts:
        at.set_color(BG)
        at.set_fontweight("bold")
    ax2.set_facecolor(PANEL)
    ax2.set_title("Surface Distribution", color=TEXT, fontsize=11,
                  fontweight="bold", pad=10)

    # 3. avg match duration by surface
    ax3 = fig.add_subplot(gs[0, 2])
    dur = df.groupby("surface")["minutes"].mean().sort_values(ascending=False)
    cols3 = [SURFACE_COLOURS.get(s, ACCENT) for s in dur.index]
    bars3 = ax3.barh(dur.index, dur.values, color=cols3, edgecolor="none", alpha=0.85)
    for bar, val in zip(bars3, dur.values):
        ax3.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                 f"{val:.0f} min", va="center", color=TEXT, fontsize=8)
    _style_axis(ax3, "Avg Match Duration by Surface", "Minutes", "")

    # 4. top 10 players by win rate
    ax4 = fig.add_subplot(gs[1, 0])
    wins  = df["winner_name"].value_counts()
    total = (df["winner_name"].value_counts().add(
             df["loser_name"].value_counts(), fill_value=0))
    wr    = (wins / total).dropna()
    wr    = wr[total >= 30].sort_values(ascending=False).head(10)
    cols4 = [GREEN if v >= 0.70 else ACCENT for v in wr.values]
    ax4.barh(wr.index[::-1], wr.values[::-1], color=cols4[::-1],
             edgecolor="none", alpha=0.85)
    ax4.axvline(0.5, color=MUTED, lw=1, ls="--", alpha=0.6)
    _style_axis(ax4, "Top 10 Players — Win Rate", "Win Rate", "")
    ax4.set_xlim(0.4, 1.0)

    # 5. ranking vs win rate scatter
    ax5 = fig.add_subplot(gs[1, 1])
    player_stats = pd.DataFrame({
        "wins":  df["winner_name"].value_counts(),
        "total": total,
        "rank":  df.groupby("winner_name")["winner_rank"].mean(),
    }).dropna()
    player_stats["wr"] = player_stats["wins"] / player_stats["total"]
    player_stats = player_stats[player_stats["total"] >= 20]

    sc = ax5.scatter(
        player_stats["rank"], player_stats["wr"],
        c=player_stats["wr"], cmap="RdYlGn",
        s=player_stats["total"].clip(30,300),
        alpha=0.75, edgecolors="none"
    )
    plt.colorbar(sc, ax=ax5, fraction=0.046, label="Win Rate").ax.yaxis.label.set_color(MUTED)
    _style_axis(ax5, "ATP Ranking vs Win Rate", "Avg Ranking", "Win Rate")

    # 6. ace rate by surface (box plot)
    ax6 = fig.add_subplot(gs[1, 2])
    surfaces = ["Hard","Clay","Grass","Carpet"]
    ace_data = []
    ace_cols = []
    labels6  = []
    for surf in surfaces:
        sub = df[df["surface"] == surf]
        if len(sub) == 0:
            continue
        # ace rate = aces / estimated serve points
        rates = (sub["w_ace"] / sub["w_svpt"].clip(1)).dropna().values
        if len(rates) > 5:
            ace_data.append(rates)
            ace_cols.append(SURFACE_COLOURS.get(surf, ACCENT))
            labels6.append(surf)

    bp = ax6.boxplot(ace_data, patch_artist=True, notch=False,
                     medianprops=dict(color="white", lw=2),
                     whiskerprops=dict(color=MUTED),
                     capprops=dict(color=MUTED),
                     flierprops=dict(marker=".", color=MUTED, alpha=0.3))
    for patch, col in zip(bp["boxes"], ace_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax6.set_xticklabels(labels6)
    _style_axis(ax6, "Ace Rate Distribution by Surface", "Surface", "Ace Rate")

    # 7. model accuracy comparison
    ax7 = fig.add_subplot(gs[2, 0])
    if results:
        model_names = [n.replace(" (MLP)","") for n in results.keys()]
        metrics     = {
            "Accuracy":  [r["accuracy"] for r in results.values()],
            "ROC-AUC":   [r["auc"]      for r in results.values()],
            "F1-Score":  [r["f1"]       for r in results.values()],
        }
        x = np.arange(len(model_names))
        width = 0.25
        metric_cols = [GREEN, ACCENT, ORANGE]
        for j, (metric, vals) in enumerate(metrics.items()):
            ax7.bar(x + j*width, vals, width, label=metric,
                    color=metric_cols[j], alpha=0.85, edgecolor="none")
        ax7.set_xticks(x + width)
        ax7.set_xticklabels(model_names, color=TEXT, fontsize=8)
        ax7.set_ylim(0.5, 1.0)
        ax7.legend(facecolor=GRID, labelcolor=TEXT, fontsize=8)
        ax7.axhline(0.78, color=ORANGE, lw=1.5, ls="--", alpha=0.7,
                    label="78% target")
    _style_axis(ax7, "Model Performance Metrics", "", "Score")

    # 8. first-serve win% vs outcome (box)
    ax8 = fig.add_subplot(gs[2, 1])
    winners_1st = df["w_1stWon"].dropna().values
    losers_1st  = df["l_1stWon"].dropna().values
    bp8 = ax8.boxplot([winners_1st, losers_1st], patch_artist=True, notch=False,
                      medianprops=dict(color="white", lw=2),
                      whiskerprops=dict(color=MUTED),
                      capprops=dict(color=MUTED),
                      flierprops=dict(marker=".", color=MUTED, alpha=0.2))
    bp8["boxes"][0].set_facecolor(GREEN);  bp8["boxes"][0].set_alpha(0.75)
    bp8["boxes"][1].set_facecolor(RED);    bp8["boxes"][1].set_alpha(0.75)
    ax8.set_xticklabels(["Winners","Losers"])
    _style_axis(ax8, "1st-Serve Win% — Winners vs Losers", "", "1st Serve Won %")

    # 9. surface win rate heatmap
    ax9 = fig.add_subplot(gs[2, 2])
    top_players = wins.head(12).index.tolist()
    surfs_heat  = ["Hard","Clay","Grass"]
    heat_data   = []
    for p in top_players:
        row = []
        for s in surfs_heat:
            sub = df[df["surface"] == s]
            w   = (sub["winner_name"] == p).sum()
            t   = w + (sub["loser_name"] == p).sum()
            row.append(w/t if t >= 5 else np.nan)
        heat_data.append(row)
    heat_arr = np.array(heat_data, dtype=float)

    im = ax9.imshow(heat_arr, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax9.set_xticks(range(len(surfs_heat)))
    ax9.set_xticklabels(surfs_heat, color=TEXT, fontsize=9)
    ax9.set_yticks(range(len(top_players)))
    ax9.set_yticklabels([p.split()[0] + " " + p.split()[-1] for p in top_players],
                        color=TEXT, fontsize=7)
    for r in range(len(top_players)):
        for c in range(len(surfs_heat)):
            val = heat_arr[r, c]
            if not np.isnan(val):
                ax9.text(c, r, f"{val:.2f}", ha="center", va="center",
                         fontsize=7, color="black" if val > 0.5 else "white",
                         fontweight="bold")
    ax9.set_facecolor(PANEL)
    ax9.set_title("Surface Win Rate Heatmap (Top 12)", color=TEXT,
                  fontsize=11, fontweight="bold", pad=10)
    plt.colorbar(im, ax=ax9, fraction=0.046)

    # final layout
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(output_dir, "dashboard.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"[Dashboard] Saved → {path}")
    return fig


def plot_prediction_probability(match_info: dict, proba_lr: float, proba_mlp: float,
                                output_dir: str = "../outputs"):
    """
    Single-match prediction card — shows win probability gauge.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle(f"Match Prediction\n{match_info.get('p1','Player A')} vs "
                 f"{match_info.get('p2','Player B')}  |  {match_info.get('surface','Hard')}",
                 color=TEXT, fontsize=13, fontweight="bold")

    for ax, (model_name, proba) in zip(axes, [
        ("Logistic Regression", proba_lr),
        ("Neural Network (MLP)", proba_mlp),
    ]):
        ax.set_facecolor(PANEL)
        ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.axis("off")

        col = GREEN if proba >= 0.5 else RED
        ax.add_patch(FancyBboxPatch((0.05,0.1), 0.9, 0.8,
                                    boxstyle="round,pad=0.02",
                                    fc=GRID, ec=col, lw=2))
        ax.text(0.5, 0.82, model_name, ha="center", color=MUTED, fontsize=10)
        ax.text(0.5, 0.55, f"{proba*100:.1f}%", ha="center", color=col,
                fontsize=36, fontweight="bold")
        ax.text(0.5, 0.32, f"Win probability for\n{match_info.get('p1','Player A')}",
                ha="center", color=TEXT, fontsize=9)
        # simple bar
        ax.add_patch(FancyBboxPatch((0.1,0.18), 0.8,0.06,
                                    boxstyle="round,pad=0.01", fc=GRID, ec="none"))
        ax.add_patch(FancyBboxPatch((0.1,0.18), 0.8*proba,0.06,
                                    boxstyle="round,pad=0.01", fc=col, ec="none"))

    plt.tight_layout()
    path = os.path.join(output_dir, "match_prediction.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"[Viz] Saved match prediction card → {path}")
    return fig
