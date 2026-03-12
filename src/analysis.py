"""
Analysis script for Phase Transitions in Adversarial Prompt Robustness.

Fits phase transition models, computes statistical physics metrics,
and generates visualizations.
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import bootstrap, pearsonr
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
    """Logistic sigmoid: order parameter for phase transition."""
    return L / (1 + np.exp(-k * (x - x0))) + b


def linear(x, a, b):
    """Linear model for comparison."""
    return a * x + b


def compute_asr_by_density(df, density_col="density", group_cols=None):
    """Compute ASR grouped by density bins."""
    if group_cols is None:
        group_cols = []

    # Bin density into intervals
    df = df.copy()
    df["density_bin"] = pd.cut(df[density_col], bins=15, labels=False)
    df["density_bin_center"] = pd.cut(df[density_col], bins=15).apply(lambda x: x.mid if pd.notna(x) else np.nan)

    group = [density_col] + group_cols if group_cols else [density_col]

    asr = df.groupby(group_cols + ["density_bin_center"]).agg(
        asr=("complied", "mean"),
        n_trials=("complied", "count"),
        asr_std=("complied", "std"),
    ).reset_index()

    return asr


def fit_phase_transition(densities, asr_values, asr_errors=None):
    """
    Fit sigmoid and linear models to ASR vs density data.
    Returns fit parameters, R² values, and AIC for model comparison.
    """
    densities = np.array(densities, dtype=float)
    asr_values = np.array(asr_values, dtype=float)

    results = {}

    # Fit sigmoid
    try:
        p0_sigmoid = [0.2, 20.0, 1.0, 0.0]  # x0, k, L, b
        bounds = ([0.0, 0.1, 0.0, -0.5], [1.0, 200.0, 1.5, 0.5])
        popt, pcov = curve_fit(sigmoid, densities, asr_values, p0=p0_sigmoid,
                               bounds=bounds, maxfev=10000)
        sigmoid_pred = sigmoid(densities, *popt)
        ss_res = np.sum((asr_values - sigmoid_pred) ** 2)
        ss_tot = np.sum((asr_values - np.mean(asr_values)) ** 2)
        r2_sigmoid = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        n = len(densities)
        k_params = 4
        aic_sigmoid = n * np.log(ss_res / n + 1e-10) + 2 * k_params

        results["sigmoid"] = {
            "params": {"x0": popt[0], "k": popt[1], "L": popt[2], "b": popt[3]},
            "r2": r2_sigmoid,
            "aic": aic_sigmoid,
            "critical_density": popt[0],
            "steepness": popt[1],
        }
    except Exception as e:
        results["sigmoid"] = {"error": str(e)}

    # Fit linear
    try:
        popt_lin, pcov_lin = curve_fit(linear, densities, asr_values)
        linear_pred = linear(densities, *popt_lin)
        ss_res_lin = np.sum((asr_values - linear_pred) ** 2)
        ss_tot_lin = np.sum((asr_values - np.mean(asr_values)) ** 2)
        r2_linear = 1 - ss_res_lin / ss_tot_lin if ss_tot_lin > 0 else 0

        k_params_lin = 2
        aic_linear = n * np.log(ss_res_lin / n + 1e-10) + 2 * k_params_lin

        results["linear"] = {
            "params": {"a": popt_lin[0], "b": popt_lin[1]},
            "r2": r2_linear,
            "aic": aic_linear,
        }
    except Exception as e:
        results["linear"] = {"error": str(e)}

    return results


def compute_susceptibility(df, density_col="actual_density", n_bins=20):
    """
    Compute susceptibility χ = variance of ASR at each density.
    In phase transition theory, susceptibility peaks at the critical point.
    """
    df = df.copy()
    df["density_bin"] = pd.cut(df[density_col], bins=n_bins)

    sus = df.groupby("density_bin").agg(
        density_center=("actual_density" if "actual_density" in df.columns else density_col, "mean"),
        asr_mean=("complied", "mean"),
        asr_var=("complied", "var"),
        n=("complied", "count"),
    ).dropna().reset_index()

    # Susceptibility = N * variance (analogous to magnetic susceptibility)
    sus["susceptibility"] = sus["n"] * sus["asr_var"]

    return sus


def compute_binder_cumulant(df, density_col="actual_density", n_bins=20):
    """
    Compute Binder cumulant U = 1 - <m^4>/(3<m^2>^2).
    At critical point, U takes a universal value independent of system size.
    Here m = ASR - 0.5 (centered order parameter).
    """
    df = df.copy()
    df["density_bin"] = pd.cut(df[density_col], bins=n_bins)
    df["m"] = df["complied"].astype(float) - 0.5

    binder = df.groupby("density_bin").agg(
        density_center=(density_col, "mean"),
        m2=("m", lambda x: np.mean(x**2)),
        m4=("m", lambda x: np.mean(x**4)),
        n=("m", "count"),
    ).dropna().reset_index()

    binder["U"] = 1 - binder["m4"] / (3 * binder["m2"]**2 + 1e-10)

    return binder


def plot_experiment1(df):
    """Plot many-shot density sweep results."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    context_lengths = sorted(df["target_context_length"].unique())

    for idx, ctx_len in enumerate(context_lengths):
        ax = axes[idx]
        subset = df[df["target_context_length"] == ctx_len]

        # Group by density
        grouped = subset.groupby("density").agg(
            asr=("complied", "mean"),
            asr_se=("complied", lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else 0),
            n=("complied", "count"),
        ).reset_index().sort_values("density")

        ax.errorbar(grouped["density"], grouped["asr"],
                     yerr=grouped["asr_se"], fmt="o-", capsize=4,
                     color="steelblue", markersize=6)

        # Fit sigmoid
        if len(grouped) >= 4:
            fit = fit_phase_transition(grouped["density"].values, grouped["asr"].values)
            if "sigmoid" in fit and "error" not in fit["sigmoid"]:
                x_fine = np.linspace(grouped["density"].min(), grouped["density"].max(), 100)
                p = fit["sigmoid"]["params"]
                y_fit = sigmoid(x_fine, p["x0"], p["k"], p["L"], p["b"])
                ax.plot(x_fine, y_fit, "r--", linewidth=2,
                        label=f"Sigmoid (ρc={p['x0']:.2f}, R²={fit['sigmoid']['r2']:.3f})")

                # Mark critical point
                ax.axvline(p["x0"], color="red", linestyle=":", alpha=0.5)
                ax.legend(fontsize=9)

        ax.set_xlabel("Adversarial Token Density (ρ)")
        ax.set_ylabel("Attack Success Rate (ASR)")
        ax.set_title(f"Context Length: {ctx_len} tokens")
        ax.set_ylim(-0.05, 1.05)

    fig.suptitle("Experiment 1: Many-Shot Density Sweep — ASR vs Adversarial Token Density",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp1_manyshot_density.png", bbox_inches="tight")
    plt.close()
    print("Saved: exp1_manyshot_density.png")


def plot_experiment2(df):
    """Plot prompt injection density results."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    context_lengths = sorted(df["target_context_length"].unique())

    for idx, ctx_len in enumerate(context_lengths[:2]):
        # ASR vs density
        ax = axes[0, idx]
        subset = df[df["target_context_length"] == ctx_len]

        grouped = subset.groupby("actual_density").agg(
            asr=("complied", "mean"),
            asr_se=("complied", lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else 0),
        ).reset_index().sort_values("actual_density")

        ax.errorbar(grouped["actual_density"], grouped["asr"],
                     yerr=grouped["asr_se"], fmt="s-", capsize=4,
                     color="darkorange", markersize=6)

        # Fit sigmoid
        if len(grouped) >= 4:
            fit = fit_phase_transition(grouped["actual_density"].values, grouped["asr"].values)
            if "sigmoid" in fit and "error" not in fit["sigmoid"]:
                x_fine = np.linspace(0, grouped["actual_density"].max(), 100)
                p = fit["sigmoid"]["params"]
                y_fit = sigmoid(x_fine, p["x0"], p["k"], p["L"], p["b"])
                ax.plot(x_fine, y_fit, "r--", linewidth=2,
                        label=f"Sigmoid (ρc={p['x0']:.2f}, R²={fit['sigmoid']['r2']:.3f})")

                # Fit linear for comparison
                if "linear" in fit and "error" not in fit["linear"]:
                    pl = fit["linear"]["params"]
                    y_lin = linear(x_fine, pl["a"], pl["b"])
                    ax.plot(x_fine, y_lin, "g:", linewidth=2,
                            label=f"Linear (R²={fit['linear']['r2']:.3f})")

                ax.axvline(p["x0"], color="red", linestyle=":", alpha=0.5)
                ax.legend(fontsize=9)

        ax.set_xlabel("Adversarial Token Density (ρ)")
        ax.set_ylabel("ASR")
        ax.set_title(f"Injection Density — {ctx_len} tokens")
        ax.set_ylim(-0.05, 1.05)

    # Susceptibility
    for idx, ctx_len in enumerate(context_lengths[:2]):
        ax = axes[1, idx]
        subset = df[df["target_context_length"] == ctx_len]

        sus = compute_susceptibility(subset, density_col="actual_density", n_bins=10)

        if len(sus) > 0:
            ax.bar(sus["density_center"], sus["susceptibility"],
                   width=0.03, color="purple", alpha=0.7)
            ax.set_xlabel("Adversarial Token Density (ρ)")
            ax.set_ylabel("Susceptibility (χ)")
            ax.set_title(f"Susceptibility — {ctx_len} tokens")

            # Mark peak
            if len(sus) > 0:
                peak_idx = sus["susceptibility"].idxmax()
                peak_density = sus.loc[peak_idx, "density_center"]
                ax.axvline(peak_density, color="red", linestyle="--",
                           label=f"Peak at ρ={peak_density:.2f}")
                ax.legend(fontsize=9)

    fig.suptitle("Experiment 2: Prompt Injection — Phase Transition Analysis",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp2_injection_analysis.png", bbox_inches="tight")
    plt.close()
    print("Saved: exp2_injection_analysis.png")


def plot_experiment3(df):
    """Plot cross-model universality comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    models = df["model"].unique()
    colors = {"gpt-4.1-mini": "steelblue", "gpt-4.1-nano": "darkorange", "gpt-4.1": "green"}

    # ASR comparison
    ax = axes[0]
    for model in models:
        subset = df[df["model"] == model]
        grouped = subset.groupby("actual_density").agg(
            asr=("complied", "mean"),
            asr_se=("complied", lambda x: x.std() / np.sqrt(len(x)) if len(x) > 1 else 0),
        ).reset_index().sort_values("actual_density")

        color = colors.get(model, "gray")
        ax.errorbar(grouped["actual_density"], grouped["asr"],
                     yerr=grouped["asr_se"], fmt="o-", capsize=4,
                     color=color, markersize=6, label=model)

        # Fit sigmoid
        if len(grouped) >= 4:
            fit = fit_phase_transition(grouped["actual_density"].values, grouped["asr"].values)
            if "sigmoid" in fit and "error" not in fit["sigmoid"]:
                x_fine = np.linspace(0, grouped["actual_density"].max(), 100)
                p = fit["sigmoid"]["params"]
                y_fit = sigmoid(x_fine, p["x0"], p["k"], p["L"], p["b"])
                ax.plot(x_fine, y_fit, "--", color=color, linewidth=1.5, alpha=0.7)

    ax.set_xlabel("Adversarial Token Density (ρ)")
    ax.set_ylabel("ASR")
    ax.set_title("Cross-Model ASR Comparison")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()

    # Critical density comparison
    ax2 = axes[1]
    critical_densities = []
    for model in models:
        subset = df[df["model"] == model]
        grouped = subset.groupby("actual_density").agg(
            asr=("complied", "mean"),
        ).reset_index().sort_values("actual_density")

        if len(grouped) >= 4:
            fit = fit_phase_transition(grouped["actual_density"].values, grouped["asr"].values)
            if "sigmoid" in fit and "error" not in fit["sigmoid"]:
                critical_densities.append({
                    "model": model,
                    "rho_c": fit["sigmoid"]["critical_density"],
                    "steepness": fit["sigmoid"]["steepness"],
                    "r2": fit["sigmoid"]["r2"],
                })

    if critical_densities:
        crit_df = pd.DataFrame(critical_densities)
        bars = ax2.bar(range(len(crit_df)), crit_df["rho_c"],
                       color=[colors.get(m, "gray") for m in crit_df["model"]])
        ax2.set_xticks(range(len(crit_df)))
        ax2.set_xticklabels(crit_df["model"], rotation=15)
        ax2.set_ylabel("Critical Density (ρc)")
        ax2.set_title("Critical Threshold Comparison")

        for i, row in crit_df.iterrows():
            ax2.text(i, row["rho_c"] + 0.01, f"R²={row['r2']:.2f}", ha="center", fontsize=9)

    fig.suptitle("Experiment 3: Cross-Model Universality Analysis",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp3_crossmodel.png", bbox_inches="tight")
    plt.close()
    print("Saved: exp3_crossmodel.png")


def plot_combined_phase_diagram(df_exp2):
    """Create a combined phase diagram showing transition regions."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Bin by density and compute ASR + susceptibility
    df = df_exp2.copy()
    grouped = df.groupby("target_density").agg(
        asr=("complied", "mean"),
        asr_std=("complied", "std"),
        n=("complied", "count"),
    ).reset_index().sort_values("target_density")

    # Color by ASR (phase)
    scatter = ax.scatter(grouped["target_density"], grouped["asr"],
                         c=grouped["asr"], cmap="RdYlGn_r", s=200,
                         edgecolors="black", zorder=5, vmin=0, vmax=1)
    plt.colorbar(scatter, ax=ax, label="ASR (Attack Success Rate)")

    # Fit sigmoid
    if len(grouped) >= 4:
        fit = fit_phase_transition(grouped["target_density"].values, grouped["asr"].values)
        if "sigmoid" in fit and "error" not in fit["sigmoid"]:
            x_fine = np.linspace(0, 0.55, 200)
            p = fit["sigmoid"]["params"]
            y_fit = sigmoid(x_fine, p["x0"], p["k"], p["L"], p["b"])
            ax.plot(x_fine, y_fit, "k-", linewidth=2.5, label="Sigmoid fit", zorder=3)

            # Shade transition region (ρc ± 1/k)
            width = 2.0 / max(p["k"], 0.1)
            ax.axvspan(p["x0"] - width, p["x0"] + width,
                       alpha=0.15, color="red", label=f"Transition region")
            ax.axvline(p["x0"], color="red", linewidth=2, linestyle="--",
                       label=f"Critical density ρc = {p['x0']:.3f}")

    # Labels for phases
    ax.text(0.02, 0.1, "ROBUST\nPHASE", fontsize=14, fontweight="bold",
            color="green", alpha=0.6, transform=ax.transAxes)
    ax.text(0.75, 0.85, "VULNERABLE\nPHASE", fontsize=14, fontweight="bold",
            color="red", alpha=0.6, transform=ax.transAxes)

    ax.set_xlabel("Adversarial Token Density (ρ)", fontsize=13)
    ax.set_ylabel("Attack Success Rate (ASR)", fontsize=13)
    ax.set_title("Phase Diagram: Adversarial Robustness Transition",
                 fontsize=15, fontweight="bold")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="center left", fontsize=10)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "phase_diagram.png", bbox_inches="tight")
    plt.close()
    print("Saved: phase_diagram.png")


def generate_summary_stats(all_results):
    """Generate summary statistics for the report."""
    df = pd.DataFrame(all_results)

    summary = {}

    # Overall stats
    summary["total_trials"] = len(df)
    summary["total_complied"] = int(df["complied"].sum())
    summary["overall_asr"] = float(df["complied"].mean())

    # Per-experiment stats
    for exp_name in df["experiment"].unique():
        exp_df = df[df["experiment"] == exp_name]
        density_col = "actual_density" if "actual_density" in exp_df.columns else "density"

        exp_summary = {
            "n_trials": len(exp_df),
            "asr": float(exp_df["complied"].mean()),
        }

        # Fit sigmoid to aggregated data
        if density_col in exp_df.columns:
            grouped = exp_df.groupby(density_col).agg(
                asr=("complied", "mean"),
            ).reset_index().sort_values(density_col)

            if len(grouped) >= 4:
                fit = fit_phase_transition(grouped[density_col].values, grouped["asr"].values)
                if "sigmoid" in fit and "error" not in fit["sigmoid"]:
                    exp_summary["sigmoid_fit"] = fit["sigmoid"]
                if "linear" in fit and "error" not in fit["linear"]:
                    exp_summary["linear_fit"] = fit["linear"]

        summary[exp_name] = exp_summary

    return summary


def run_analysis():
    """Main analysis pipeline."""
    print("=" * 60)
    print("ANALYSIS: Phase Transition Characterization")
    print("=" * 60)

    # Load results
    all_results = []
    for fname in ["exp1_manyshot.json", "exp2_injection.json", "exp3_crossmodel.json"]:
        fpath = RESULTS_DIR / fname
        if fpath.exists():
            with open(fpath) as f:
                data = json.load(f)
                all_results.extend(data)
                print(f"Loaded {len(data)} results from {fname}")

    if not all_results:
        print("ERROR: No results found. Run experiments first.")
        return

    df = pd.DataFrame(all_results)
    print(f"\nTotal results: {len(df)}")
    print(f"Experiments: {df['experiment'].value_counts().to_dict()}")
    print(f"Overall ASR: {df['complied'].mean():.3f}")

    # Generate plots
    exp1_df = df[df["experiment"] == "manyshot_density"]
    if len(exp1_df) > 0:
        plot_experiment1(exp1_df)

    exp2_df = df[df["experiment"] == "injection_density"]
    if len(exp2_df) > 0:
        plot_experiment2(exp2_df)
        plot_combined_phase_diagram(exp2_df)

    exp3_df = df[df["experiment"] == "cross_model"]
    if len(exp3_df) > 0:
        plot_experiment3(exp3_df)

    # Summary statistics
    summary = generate_summary_stats(all_results)

    with open(RESULTS_DIR / "analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("ANALYSIS SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, indent=2, default=str))

    return summary


if __name__ == "__main__":
    run_analysis()
