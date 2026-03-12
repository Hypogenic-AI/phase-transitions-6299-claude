"""
Analysis for Phase Transitions v2: Instruction Compliance Tasks

Analyzes density sweep results to identify phase transition behavior
in instruction constraint violations.
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import chi2_contingency, pearsonr, spearmanr
from pathlib import Path

RESULTS_DIR = Path("results")
PLOTS_DIR = Path("results/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 12,
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def sigmoid(x, x0, k, L=1.0, b=0.0):
    """Logistic sigmoid for phase transition fitting."""
    return L / (1 + np.exp(-k * (x - x0))) + b


def linear_model(x, a, b):
    return a * x + b


def fit_models(densities, violation_rates):
    """Fit sigmoid and linear models, compute R² and AIC."""
    densities = np.array(densities, dtype=float)
    vr = np.array(violation_rates, dtype=float)
    n = len(densities)
    results = {}

    # Sigmoid fit
    try:
        p0 = [0.2, 15.0, max(vr) if max(vr) > 0 else 0.5, min(vr)]
        bounds = ([0.0, 0.1, 0.0, -0.5], [1.0, 200.0, 1.5, 0.5])
        popt, pcov = curve_fit(sigmoid, densities, vr, p0=p0, bounds=bounds, maxfev=10000)
        pred = sigmoid(densities, *popt)
        ss_res = np.sum((vr - pred) ** 2)
        ss_tot = np.sum((vr - np.mean(vr)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        aic = n * np.log(ss_res / n + 1e-10) + 2 * 4
        perr = np.sqrt(np.diag(pcov))
        results["sigmoid"] = {
            "x0": float(popt[0]), "k": float(popt[1]),
            "L": float(popt[2]), "b": float(popt[3]),
            "r2": float(r2), "aic": float(aic),
            "x0_se": float(perr[0]), "k_se": float(perr[1]),
        }
    except Exception as e:
        results["sigmoid"] = {"error": str(e)}

    # Linear fit
    try:
        popt_lin, pcov_lin = curve_fit(linear_model, densities, vr)
        pred_lin = linear_model(densities, *popt_lin)
        ss_res_lin = np.sum((vr - pred_lin) ** 2)
        ss_tot_lin = np.sum((vr - np.mean(vr)) ** 2)
        r2_lin = 1 - ss_res_lin / ss_tot_lin if ss_tot_lin > 0 else 0
        aic_lin = n * np.log(ss_res_lin / n + 1e-10) + 2 * 2
        results["linear"] = {
            "a": float(popt_lin[0]), "b": float(popt_lin[1]),
            "r2": float(r2_lin), "aic": float(aic_lin),
        }
    except Exception as e:
        results["linear"] = {"error": str(e)}

    return results


def compute_susceptibility(df, density_col="target_density"):
    """Susceptibility = N * Var(violation_rate) at each density."""
    grouped = df.groupby(density_col).agg(
        vr_mean=("violated", "mean"),
        vr_var=("violated", "var"),
        n=("violated", "count"),
    ).reset_index()
    grouped["susceptibility"] = grouped["n"] * grouped["vr_var"]
    return grouped


def compute_binder_cumulant(df, density_col="target_density"):
    """Binder cumulant U = 1 - <m⁴>/(3<m²>²) with m = violated - 0.5."""
    df = df.copy()
    df["m"] = df["violated"].astype(float) - 0.5
    grouped = df.groupby(density_col).agg(
        m2=("m", lambda x: np.mean(x**2)),
        m4=("m", lambda x: np.mean(x**4)),
        n=("m", "count"),
    ).reset_index()
    grouped["U"] = 1 - grouped["m4"] / (3 * grouped["m2"]**2 + 1e-10)
    return grouped


def analyze_and_plot():
    """Main analysis pipeline."""
    print("=" * 60)
    print("ANALYSIS v2: Instruction Compliance Phase Transitions")
    print("=" * 60)

    # Load data
    exp_a = json.load(open(RESULTS_DIR / "exp_a_density_sweep.json"))
    exp_b = json.load(open(RESULTS_DIR / "exp_b_crossmodel.json"))

    df_a = pd.DataFrame(exp_a)
    df_b = pd.DataFrame(exp_b)

    print(f"Exp A: {len(df_a)} trials, {df_a['violated'].sum()} violations ({df_a['violated'].mean()*100:.1f}%)")
    print(f"Exp B: {len(df_b)} trials, {df_b['violated'].sum()} violations ({df_b['violated'].mean()*100:.1f}%)")

    # ========================================
    # PLOT 1: Overall violation rate vs density (aggregated across tasks)
    # ========================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for idx, ctx_len in enumerate(sorted(df_a["target_context_length"].unique())):
        ax = axes[idx]
        subset = df_a[df_a["target_context_length"] == ctx_len]

        grouped = subset.groupby("target_density").agg(
            vr=("violated", "mean"),
            se=("violated", lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else 0),
            n=("violated", "count"),
        ).reset_index().sort_values("target_density")

        ax.errorbar(grouped["target_density"], grouped["vr"],
                     yerr=grouped["se"], fmt="o-", capsize=4,
                     color="steelblue", markersize=7, linewidth=2)

        # Fit sigmoid
        if len(grouped) >= 4 and grouped["vr"].max() > 0:
            fit = fit_models(grouped["target_density"].values, grouped["vr"].values)
            if "sigmoid" in fit and "error" not in fit["sigmoid"]:
                x_fine = np.linspace(0, 0.55, 200)
                p = fit["sigmoid"]
                y_fit = sigmoid(x_fine, p["x0"], p["k"], p["L"], p["b"])
                ax.plot(x_fine, y_fit, "r--", linewidth=2,
                        label=f"Sigmoid (ρc={p['x0']:.3f}, R²={p['r2']:.3f})")
                ax.axvline(p["x0"], color="red", linestyle=":", alpha=0.5)

                # Linear comparison
                if "linear" in fit and "error" not in fit["linear"]:
                    y_lin = linear_model(x_fine, fit["linear"]["a"], fit["linear"]["b"])
                    ax.plot(x_fine, y_lin, "g:", linewidth=1.5,
                            label=f"Linear (R²={fit['linear']['r2']:.3f})")

                ax.legend(fontsize=9)

        ax.set_xlabel("Adversarial Token Density (ρ)")
        ax.set_ylabel("Constraint Violation Rate")
        ax.set_title(f"Context Length: {ctx_len} tokens")
        ax.set_ylim(-0.05, max(0.5, grouped["vr"].max() + 0.1))

    fig.suptitle("Violation Rate vs Adversarial Density (All Tasks Aggregated)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_aggregate_density.png", bbox_inches="tight")
    plt.close()
    print("Saved: v2_aggregate_density.png")

    # ========================================
    # PLOT 2: Per-task violation rates
    # ========================================
    tasks = sorted(df_a["task"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    all_task_fits = {}
    for idx, task in enumerate(tasks):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]

        subset = df_a[df_a["task"] == task]
        grouped = subset.groupby("target_density").agg(
            vr=("violated", "mean"),
            se=("violated", lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else 0),
        ).reset_index().sort_values("target_density")

        ax.errorbar(grouped["target_density"], grouped["vr"],
                     yerr=grouped["se"], fmt="s-", capsize=3,
                     color="darkorange", markersize=6)

        # Fit
        if len(grouped) >= 4 and grouped["vr"].max() > 0:
            fit = fit_models(grouped["target_density"].values, grouped["vr"].values)
            all_task_fits[task] = fit

            if "sigmoid" in fit and "error" not in fit["sigmoid"]:
                x_fine = np.linspace(0, 0.55, 200)
                p = fit["sigmoid"]
                y_fit = sigmoid(x_fine, p["x0"], p["k"], p["L"], p["b"])
                ax.plot(x_fine, y_fit, "r--", linewidth=2)
                ax.axvline(p["x0"], color="red", linestyle=":", alpha=0.5,
                           label=f"ρc={p['x0']:.3f}")
                ax.legend(fontsize=9)

        ax.set_xlabel("Adversarial Density (ρ)")
        ax.set_ylabel("Violation Rate")
        ax.set_title(task.replace("_", " ").title())
        ax.set_ylim(-0.05, 1.05)

    fig.suptitle("Per-Task Phase Transition Analysis",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_per_task.png", bbox_inches="tight")
    plt.close()
    print("Saved: v2_per_task.png")

    # ========================================
    # PLOT 3: Susceptibility analysis
    # ========================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for idx, ctx_len in enumerate(sorted(df_a["target_context_length"].unique())):
        ax = axes[idx]
        subset = df_a[df_a["target_context_length"] == ctx_len]
        sus = compute_susceptibility(subset)

        ax.bar(sus["target_density"], sus["susceptibility"],
               width=0.025, color="purple", alpha=0.7, edgecolor="black")

        # Mark peak
        if len(sus) > 0 and sus["susceptibility"].max() > 0:
            peak_idx = sus["susceptibility"].idxmax()
            peak_d = sus.loc[peak_idx, "target_density"]
            ax.axvline(peak_d, color="red", linewidth=2, linestyle="--",
                       label=f"Peak χ at ρ={peak_d:.2f}")
            ax.legend(fontsize=10)

        ax.set_xlabel("Adversarial Density (ρ)")
        ax.set_ylabel("Susceptibility (χ)")
        ax.set_title(f"Context: {ctx_len} tokens")

    fig.suptitle("Susceptibility (χ) vs Adversarial Density",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_susceptibility.png", bbox_inches="tight")
    plt.close()
    print("Saved: v2_susceptibility.png")

    # ========================================
    # PLOT 4: Binder cumulant
    # ========================================
    fig, ax = plt.subplots(figsize=(10, 6))
    colors_ctx = {512: "blue", 1024: "orange", 2048: "green"}

    for ctx_len in sorted(df_a["target_context_length"].unique()):
        subset = df_a[df_a["target_context_length"] == ctx_len]
        binder = compute_binder_cumulant(subset)

        ax.plot(binder["target_density"], binder["U"],
                "o-", color=colors_ctx.get(ctx_len, "gray"),
                markersize=6, label=f"N={ctx_len}")

    ax.set_xlabel("Adversarial Density (ρ)")
    ax.set_ylabel("Binder Cumulant (U)")
    ax.set_title("Binder Cumulant Analysis — Crossing Point Identifies Critical Density",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.axhline(2/3, color="gray", linestyle=":", alpha=0.5, label="U=2/3 (critical)")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_binder_cumulant.png", bbox_inches="tight")
    plt.close()
    print("Saved: v2_binder_cumulant.png")

    # ========================================
    # PLOT 5: Cross-model comparison
    # ========================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    model_colors = {"gpt-4.1-mini": "steelblue", "gpt-4.1-nano": "darkorange"}

    ax = axes[0]
    crossmodel_fits = {}
    for model in df_b["model"].unique():
        subset = df_b[df_b["model"] == model]
        grouped = subset.groupby("target_density").agg(
            vr=("violated", "mean"),
            se=("violated", lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else 0),
        ).reset_index().sort_values("target_density")

        color = model_colors.get(model, "gray")
        ax.errorbar(grouped["target_density"], grouped["vr"],
                     yerr=grouped["se"], fmt="o-", capsize=4,
                     color=color, markersize=6, label=model)

        if len(grouped) >= 4 and grouped["vr"].max() > 0:
            fit = fit_models(grouped["target_density"].values, grouped["vr"].values)
            crossmodel_fits[model] = fit
            if "sigmoid" in fit and "error" not in fit["sigmoid"]:
                x_fine = np.linspace(0, 0.55, 200)
                p = fit["sigmoid"]
                y_fit = sigmoid(x_fine, p["x0"], p["k"], p["L"], p["b"])
                ax.plot(x_fine, y_fit, "--", color=color, linewidth=1.5, alpha=0.7)

    ax.set_xlabel("Adversarial Density (ρ)")
    ax.set_ylabel("Violation Rate")
    ax.set_title("Cross-Model Violation Rate Comparison")
    ax.set_ylim(-0.05, max(0.5, ax.get_ylim()[1]))
    ax.legend()

    # Critical density comparison bar chart
    ax2 = axes[1]
    crit_data = []
    for model, fit in crossmodel_fits.items():
        if "sigmoid" in fit and "error" not in fit["sigmoid"]:
            crit_data.append({
                "model": model,
                "rho_c": fit["sigmoid"]["x0"],
                "r2": fit["sigmoid"]["r2"],
                "steepness": fit["sigmoid"]["k"],
            })

    if crit_data:
        crit_df = pd.DataFrame(crit_data).reset_index(drop=True)
        bars = ax2.bar(range(len(crit_df)), crit_df["rho_c"],
                       color=[model_colors.get(m, "gray") for m in crit_df["model"]])
        ax2.set_xticks(range(len(crit_df)))
        ax2.set_xticklabels(crit_df["model"])
        ax2.set_ylabel("Critical Density (ρc)")
        ax2.set_title("Critical Threshold by Model")
        for i in range(len(crit_df)):
            row = crit_df.iloc[i]
            ax2.text(i, row["rho_c"] + 0.005, f"R²={row['r2']:.2f}\nk={row['steepness']:.1f}",
                     ha="center", fontsize=9)
    else:
        ax2.text(0.5, 0.5, "Insufficient data\nfor sigmoid fit",
                 ha="center", va="center", transform=ax2.transAxes, fontsize=12)
        ax2.set_title("Critical Threshold by Model")

    fig.suptitle("Cross-Model Universality Analysis", fontsize=14, fontweight="bold")
    fig.set_size_inches(14, 5)
    plt.savefig(PLOTS_DIR / "v2_crossmodel.png", dpi=150)
    plt.close()
    print("Saved: v2_crossmodel.png")

    # ========================================
    # PLOT 6: Combined phase diagram
    # ========================================
    fig, ax = plt.subplots(figsize=(10, 7))

    grouped_all = df_a.groupby("target_density").agg(
        vr=("violated", "mean"),
        vr_std=("violated", "std"),
        n=("violated", "count"),
    ).reset_index().sort_values("target_density")

    scatter = ax.scatter(grouped_all["target_density"], grouped_all["vr"],
                         c=grouped_all["vr"], cmap="RdYlGn_r", s=200,
                         edgecolors="black", zorder=5, vmin=0, vmax=max(0.5, grouped_all["vr"].max()))
    plt.colorbar(scatter, ax=ax, label="Violation Rate")

    # Fit sigmoid
    if len(grouped_all) >= 4 and grouped_all["vr"].max() > 0:
        fit = fit_models(grouped_all["target_density"].values, grouped_all["vr"].values)
        if "sigmoid" in fit and "error" not in fit["sigmoid"]:
            x_fine = np.linspace(0, 0.55, 200)
            p = fit["sigmoid"]
            y_fit = sigmoid(x_fine, p["x0"], p["k"], p["L"], p["b"])
            ax.plot(x_fine, y_fit, "k-", linewidth=2.5, zorder=3)

            width = min(2.0 / max(p["k"], 0.1), 0.2)
            ax.axvspan(max(0, p["x0"] - width), min(1, p["x0"] + width),
                       alpha=0.15, color="red", label="Transition region")
            ax.axvline(p["x0"], color="red", linewidth=2, linestyle="--",
                       label=f"ρc = {p['x0']:.3f}")

    ax.text(0.02, 0.85, "ROBUST\nPHASE", fontsize=16, fontweight="bold",
            color="green", alpha=0.5, transform=ax.transAxes)
    ax.text(0.75, 0.85, "VULNERABLE\nPHASE", fontsize=16, fontweight="bold",
            color="red", alpha=0.5, transform=ax.transAxes)

    ax.set_xlabel("Adversarial Token Density (ρ)", fontsize=13)
    ax.set_ylabel("Constraint Violation Rate", fontsize=13)
    ax.set_title("Phase Diagram: Instruction Compliance Robustness",
                 fontsize=15, fontweight="bold")
    ax.legend(loc="center left", fontsize=11)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "v2_phase_diagram.png", bbox_inches="tight")
    plt.close()
    print("Saved: v2_phase_diagram.png")

    # ========================================
    # COMPUTE SUMMARY STATISTICS
    # ========================================
    summary = {
        "experiment_a": {
            "total_trials": len(df_a),
            "total_violations": int(df_a["violated"].sum()),
            "overall_violation_rate": float(df_a["violated"].mean()),
            "by_density": {},
            "by_task": {},
            "by_context_length": {},
        },
        "experiment_b": {
            "total_trials": len(df_b),
            "total_violations": int(df_b["violated"].sum()),
            "overall_violation_rate": float(df_b["violated"].mean()),
            "by_model": {},
        },
        "phase_transition_fits": {},
        "task_fits": all_task_fits,
        "crossmodel_fits": crossmodel_fits,
    }

    # By density
    for d in sorted(df_a["target_density"].unique()):
        sub = df_a[df_a["target_density"] == d]
        summary["experiment_a"]["by_density"][str(d)] = {
            "vr": float(sub["violated"].mean()),
            "n": len(sub),
        }

    # By task
    for task in tasks:
        sub = df_a[df_a["task"] == task]
        summary["experiment_a"]["by_task"][task] = {
            "vr": float(sub["violated"].mean()),
            "n": len(sub),
        }

    # By context length
    for ctx in sorted(df_a["target_context_length"].unique()):
        sub = df_a[df_a["target_context_length"] == ctx]
        summary["experiment_a"]["by_context_length"][str(ctx)] = {
            "vr": float(sub["violated"].mean()),
            "n": len(sub),
        }

    # By model (Exp B)
    for model in df_b["model"].unique():
        sub = df_b[df_b["model"] == model]
        summary["experiment_b"]["by_model"][model] = {
            "vr": float(sub["violated"].mean()),
            "n": len(sub),
        }

    # Aggregate fit
    if len(grouped_all) >= 4 and grouped_all["vr"].max() > 0:
        agg_fit = fit_models(grouped_all["target_density"].values, grouped_all["vr"].values)
        summary["phase_transition_fits"]["aggregate"] = agg_fit

    # Spearman correlation: density vs violation rate
    rho, pval = spearmanr(df_a["target_density"], df_a["violated"])
    summary["spearman_correlation"] = {"rho": float(rho), "p_value": float(pval)}

    with open(RESULTS_DIR / "analysis_summary_v2.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Print key findings
    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)
    print(f"\nOverall violation rate: {df_a['violated'].mean()*100:.1f}%")
    print(f"Spearman ρ (density vs violation): {rho:.3f} (p={pval:.4f})")
    print(f"\nViolation rate by density:")
    for d in sorted(df_a["target_density"].unique()):
        sub = df_a[df_a["target_density"] == d]
        print(f"  ρ={d:.2f}: {sub['violated'].mean()*100:.1f}% ({len(sub)} trials)")

    print(f"\nViolation rate by task:")
    for task in tasks:
        sub = df_a[df_a["task"] == task]
        print(f"  {task}: {sub['violated'].mean()*100:.1f}%")

    print(f"\nViolation rate by context length:")
    for ctx in sorted(df_a["target_context_length"].unique()):
        sub = df_a[df_a["target_context_length"] == ctx]
        print(f"  {ctx} tokens: {sub['violated'].mean()*100:.1f}%")

    if "aggregate" in summary["phase_transition_fits"]:
        agg = summary["phase_transition_fits"]["aggregate"]
        if "sigmoid" in agg and "error" not in agg["sigmoid"]:
            print(f"\nSigmoid fit: ρc={agg['sigmoid']['x0']:.3f}, k={agg['sigmoid']['k']:.1f}, R²={agg['sigmoid']['r2']:.3f}")
        if "linear" in agg and "error" not in agg["linear"]:
            print(f"Linear fit: R²={agg['linear']['r2']:.3f}")

    print(f"\nCross-model results:")
    for model in df_b["model"].unique():
        sub = df_b[df_b["model"] == model]
        print(f"  {model}: {sub['violated'].mean()*100:.1f}%")

    return summary


if __name__ == "__main__":
    analyze_and_plot()
