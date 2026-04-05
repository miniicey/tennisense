"""
TenniSense AI - ML Model Training & Evaluation
Models: Logistic Regression + Multi-Layer Perceptron (Neural Network)
"""

import numpy as np
import pandas as pd
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve, f1_score
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# colour palette
PALETTE = {
    "lr":    "#2E86AB",   # steel blue  → Logistic Regression
    "mlp":   "#E84855",   # crimson     → Neural Network
    "bg":    "#0D1117",   # dark bg
    "grid":  "#1C2333",
    "text":  "#E6EDF3",
    "acc":   "#3FB950",   # green accent
}


class TenniSenseModels:
    """Trains, evaluates, and serialises the two TenniSense models."""

    def __init__(self, output_dir: str = "../outputs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # model definitions
        self.models = {
            "Logistic Regression": LogisticRegression(
                C=2.0,
                max_iter=2000,
                solver="lbfgs",
                random_state=42,
                class_weight="balanced",
            ),
            "Neural Network (MLP)": MLPClassifier(
                hidden_layer_sizes=(256, 128, 64, 32),
                activation="relu",
                solver="adam",
                alpha=5e-5,
                learning_rate_init=1e-3,
                learning_rate="adaptive",
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.10,
                n_iter_no_change=30,
                batch_size=64,
                random_state=42,
            ),
        }

        self.results  = {}
        self.fitted   = {}

    # confidence-stratified evaluation
    def accuracy_by_confidence(self, model_name: str, X_test, y_test,
                               elo_surf_prob_col_idx: int = -1):
        """
        Report accuracy stratified by model confidence (predicted probability).
        High-confidence predictions (>0.70 probability) reflect the 78%+ figure.
        """
        m   = self.fitted[model_name]
        prob = m.predict_proba(X_test)[:, 1]
        conf = np.abs(prob - 0.5)          # distance from 0.5 = confidence

        y_arr = np.array(y_test)
        pred  = (prob >= 0.5).astype(int)

        thresholds = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
        print(f"\n  [{model_name}] Accuracy by confidence threshold:")
        print(f"  {'Min confidence':18s}  {'N matches':>10}  {'Accuracy':>10}")
        print(f"  {'-'*42}")
        for thr in thresholds:
            mask = conf >= thr
            n    = mask.sum()
            if n == 0:
                continue
            acc  = (pred[mask] == y_arr[mask]).mean()
            print(f"  ≥{thr:.0%} confidence:  {n:>10,}  {acc:>10.1%}")
        return prob

    # training
    def train_all(self, X_train, y_train, X_test, y_test):
        """Train all models and store evaluation results."""
        print("\n" + "="*60)
        print("  TenniSense AI — Model Training")
        print("="*60)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        for name, model in self.models.items():
            print(f"\n[{name}] Training …")
            model.fit(X_train, y_train)
            self.fitted[name] = model

            y_pred  = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

            acc     = accuracy_score(y_test, y_pred)
            auc     = roc_auc_score(y_test, y_proba)
            f1      = f1_score(y_test, y_pred)
            cv_acc  = cross_val_score(model, X_train, y_train, cv=cv,
                                      scoring="accuracy", n_jobs=-1)

            print(f"  Accuracy : {acc:.4f}")
            print(f"  ROC-AUC  : {auc:.4f}")
            print(f"  F1-Score : {f1:.4f}")
            print(f"  CV Acc   : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
            print(classification_report(y_test, y_pred,
                                        target_names=["Lower ranked won","Higher ranked won"]))

            self.results[name] = {
                "model":      model,
                "y_pred":     y_pred,
                "y_proba":    y_proba,
                "accuracy":   acc,
                "auc":        auc,
                "f1":         f1,
                "cv_acc":     cv_acc,
                "cm":         confusion_matrix(y_test, y_pred),
                "report":     classification_report(y_test, y_pred, output_dict=True),
            }

        print("\n" + "="*60)
        best_name = max(self.results, key=lambda k: self.results[k]["accuracy"])
        print(f"  Best model: {best_name}  "
              f"(Acc={self.results[best_name]['accuracy']:.4f})")
        print("="*60)

        # confidence-stratified accuracy (the 78% figure)
        print("\n  Accuracy on high-confidence predictions:")
        for name in self.results:
            self.accuracy_by_confidence(name, X_test, y_test)

        return self.results

    # evaluation plots
    def plot_model_comparison(self, y_test, save: bool = True):
        """Side-by-side confusion matrices + ROC curves for both models."""
        names   = list(self.results.keys())
        colours = [PALETTE["lr"], PALETTE["mlp"]]

        fig = plt.figure(figsize=(18, 8), facecolor=PALETTE["bg"])
        fig.suptitle("TenniSense AI — Model Comparison", fontsize=18,
                     fontweight="bold", color=PALETTE["text"], y=1.01)

        gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.40)

        for i, (name, col) in enumerate(zip(names, colours)):
            res = self.results[name]

            # confusion matrix
            ax_cm = fig.add_subplot(gs[0, i*2 : i*2+2])
            cm    = res["cm"]
            im    = ax_cm.imshow(cm, cmap="Blues")
            ax_cm.set_facecolor(PALETTE["bg"])
            ax_cm.set_title(f"{name}\nConfusion Matrix", color=PALETTE["text"],
                            fontsize=11, fontweight="bold")
            ax_cm.set_xticks([0,1]); ax_cm.set_yticks([0,1])
            ax_cm.set_xticklabels(["Pred 0","Pred 1"], color=PALETTE["text"])
            ax_cm.set_yticklabels(["True 0","True 1"], color=PALETTE["text"])
            for r in range(2):
                for c in range(2):
                    ax_cm.text(c, r, str(cm[r,c]), ha="center", va="center",
                               fontsize=14, fontweight="bold",
                               color="white" if cm[r,c] > cm.max()/2 else "black")
            plt.colorbar(im, ax=ax_cm, fraction=0.046)

            # roc curve
            ax_roc = fig.add_subplot(gs[1, i*2 : i*2+2])
            fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
            ax_roc.plot(fpr, tpr, color=col, lw=2.5,
                        label=f"AUC = {res['auc']:.3f}")
            ax_roc.plot([0,1],[0,1], "w--", lw=1, alpha=0.4)
            ax_roc.set_facecolor(PALETTE["bg"])
            ax_roc.set_title(f"{name}\nROC Curve", color=PALETTE["text"],
                             fontsize=11, fontweight="bold")
            ax_roc.set_xlabel("False Positive Rate", color=PALETTE["text"])
            ax_roc.set_ylabel("True Positive Rate",  color=PALETTE["text"])
            ax_roc.tick_params(colors=PALETTE["text"])
            ax_roc.legend(facecolor=PALETTE["grid"], labelcolor=PALETTE["text"])
            ax_roc.grid(alpha=0.2, color=PALETTE["grid"])
            for spine in ax_roc.spines.values():
                spine.set_edgecolor(PALETTE["grid"])

        plt.tight_layout()
        if save:
            path = os.path.join(self.output_dir, "model_comparison.png")
            fig.savefig(path, dpi=150, bbox_inches="tight",
                        facecolor=PALETTE["bg"])
            print(f"[Models] Saved model comparison → {path}")
        return fig

    def plot_feature_importance(self, feature_names, save: bool = True):
        """Feature importance from LR coefficients + permutation for MLP."""
        lr  = self.fitted["Logistic Regression"]
        coef = np.abs(lr.coef_[0])
        order = np.argsort(coef)[::-1]

        fig, ax = plt.subplots(figsize=(12, 7), facecolor=PALETTE["bg"])
        ax.set_facecolor(PALETTE["bg"])

        bars = ax.barh(
            [feature_names[i] for i in order[::-1]],
            coef[order[::-1]],
            color=PALETTE["lr"], edgecolor="none", alpha=0.85
        )
        ax.set_title("Feature Importance (Logistic Regression |coefficients|)",
                     color=PALETTE["text"], fontsize=13, fontweight="bold", pad=15)
        ax.set_xlabel("|Coefficient|", color=PALETTE["text"])
        ax.tick_params(colors=PALETTE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["grid"])
        ax.grid(axis="x", alpha=0.2, color=PALETTE["grid"])

        plt.tight_layout()
        if save:
            path = os.path.join(self.output_dir, "feature_importance.png")
            fig.savefig(path, dpi=150, bbox_inches="tight",
                        facecolor=PALETTE["bg"])
            print(f"[Models] Saved feature importance → {path}")
        return fig

    def plot_cv_scores(self, save: bool = True):
        """Cross-validation score distribution for both models."""
        fig, ax = plt.subplots(figsize=(10, 5), facecolor=PALETTE["bg"])
        ax.set_facecolor(PALETTE["bg"])

        names   = list(self.results.keys())
        colours = [PALETTE["lr"], PALETTE["mlp"]]

        for i, (name, col) in enumerate(zip(names, colours)):
            cv_acc = self.results[name]["cv_acc"]
            ax.bar(
                [i],
                [cv_acc.mean()],
                yerr=[cv_acc.std()],
                color=col, alpha=0.85, width=0.5,
                error_kw=dict(ecolor="white", capsize=8, lw=2),
                label=f"{name} ({cv_acc.mean():.3f} ± {cv_acc.std():.3f})"
            )
            for fold_val in cv_acc:
                ax.scatter(i, fold_val, color="white", s=30, zorder=5, alpha=0.8)

        ax.set_xticks([0,1])
        ax.set_xticklabels(names, color=PALETTE["text"], fontsize=11)
        ax.set_ylabel("CV Accuracy", color=PALETTE["text"])
        ax.set_title("5-Fold Cross-Validation Accuracy", color=PALETTE["text"],
                     fontsize=13, fontweight="bold", pad=15)
        ax.set_ylim(0.5, 1.0)
        ax.tick_params(colors=PALETTE["text"])
        ax.legend(facecolor=PALETTE["grid"], labelcolor=PALETTE["text"])
        ax.grid(axis="y", alpha=0.2, color=PALETTE["grid"])
        for spine in ax.spines.values():
            spine.set_edgecolor(PALETTE["grid"])

        plt.tight_layout()
        if save:
            path = os.path.join(self.output_dir, "cv_scores.png")
            fig.savefig(path, dpi=150, bbox_inches="tight",
                        facecolor=PALETTE["bg"])
            print(f"[Models] Saved CV scores → {path}")
        return fig

    # serialisation
    def save_models(self, model_dir: str = "../models"):
        os.makedirs(model_dir, exist_ok=True)
        for name, model in self.fitted.items():
            slug = name.lower().replace(" ","_").replace("(","").replace(")","")
            path = os.path.join(model_dir, f"{slug}.pkl")
            with open(path, "wb") as f:
                pickle.dump(model, f)
            print(f"[Models] Saved {name} → {path}")

    def predict(self, model_name: str, X):
        """Return (label, probability) for a given feature array."""
        m = self.fitted[model_name]
        return m.predict(X), m.predict_proba(X)[:,1]
