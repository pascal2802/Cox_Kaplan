"""Visualisations graphiques pédagogiques pour l'analyse de survie.

Ce module fournit des fonctions prêtes à l'emploi avec Matplotlib pour :
1. Tracer des courbes de survie de Kaplan-Meier en escalier avec bandes de confiance de Greenwood.
2. Représenter les temps de censure sous forme de marqueurs (+) le long de la courbe.
3. Comparer plusieurs groupes (avec affichage de la p-valeur du Log-Rank).
4. Tracer un Forest Plot des Hazard Ratios avec leurs intervalles de confiance à 95%.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from cox_km.cox_ph import CoxPHFitter
    from cox_km.kaplan_meier import KaplanMeierEstimator, LogRankResult


def plot_kaplan_meier(
    estimator: KaplanMeierEstimator,
    ax: Axes | None = None,
    ci_show: bool = True,
    show_censors: bool = True,
    color: str = "#1f77b4",
    label: str = "Survie Kaplan-Meier",
    title: str = "Courbe de Survie de Kaplan-Meier",
) -> Axes:
    """Trace une courbe de survie de Kaplan-Meier avec bande de confiance et marqueurs de censure.

    Args:
        estimator: Instance ajustée de KaplanMeierEstimator.
        ax: Axe Matplotlib cible. Si None, une nouvelle figure est créée.
        ci_show: Affiche ou non la bande de confiance ombragée à (1 - α)%.
        show_censors: Marque les individus censurés par des croix '+' sur la courbe.
        color: Couleur principale de la courbe.
        label: Libellé de la courbe dans la légende.
        title: Titre du graphique.

    Returns:
        Axes: L'axe Matplotlib contenant le tracé.
    """
    if estimator.survival_table_ is None:
        raise RuntimeError("L'estimateur doit être ajusté avec fit().")

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    times = estimator.times_
    survival = estimator.survival_function_
    table = estimator.survival_table_

    # Tracé en escalier (step plot continu à droite 'post')
    ax.step(
        times,
        survival,
        where="post",
        color=color,
        linewidth=2.0,
        label=label,
    )

    # Bande de confiance ombragée
    if ci_show:
        ci_lower = table["ci_lower"].to_numpy()
        ci_upper = table["ci_upper"].to_numpy()
        ax.fill_between(
            times,
            ci_lower,
            ci_upper,
            step="post",
            color=color,
            alpha=0.20,
            label=f"IC {int((1 - estimator.alpha) * 100)}% ({estimator.conf_type})",
        )

    # Marqueurs des censures
    if show_censors:
        censored_rows = table[table["censored"] > 0]
        if len(censored_rows) > 0:
            ax.scatter(
                censored_rows["time"],
                censored_rows["survival"],
                marker="+",
                color=color,
                s=40,
                linewidths=1.2,
                zorder=5,
                label="Censure",
            )

    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Temps écoulé", fontsize=11)
    ax.set_ylabel("Probabilité de survie S(t)", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", frameon=True)

    return ax


def plot_survival_comparison(
    estimators: dict[str, KaplanMeierEstimator],
    logrank_result: LogRankResult | None = None,
    ax: Axes | None = None,
    title: str = "Comparaison des courbes de survie",
) -> Axes:
    """Trace et compare plusieurs estimateurs de Kaplan-Meier sur le même repère.

    Args:
        estimators: Dictionnaire {nom_groupe: KaplanMeierEstimator}.
        logrank_result: Résultat optionnel du test du Log-Rank à afficher en encadré.
        ax: Axe Matplotlib cible.
        title: Titre du graphique.

    Returns:
        Axes: L'axe Matplotlib contenant le tracé.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5.5))

    palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]

    for idx, (group_name, km) in enumerate(estimators.items()):
        color = palette[idx % len(palette)]
        plot_kaplan_meier(
            km,
            ax=ax,
            ci_show=True,
            show_censors=True,
            color=color,
            label=group_name,
            title=title,
        )

    # Affichage de l'annotation du test Log-Rank
    if logrank_result is not None:
        stat = logrank_result.test_statistic
        pval = logrank_result.p_value
        p_str = "p < 0.001" if pval < 0.001 else f"p = {pval:.4f}"
        text_box = (
            f"Test du Log-Rank :\n"
            f"χ² = {stat:.2f} (ddl={logrank_result.degrees_of_freedom})\n"
            f"{p_str}"
        )
        ax.text(
            0.97,
            0.95,
            text_box,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            horizontalalignment="right",
            bbox={
                "boxstyle": "round,pad=0.5",
                "facecolor": "white",
                "edgecolor": "#cccccc",
                "alpha": 0.9,
            },
        )

    return ax


def plot_hazard_ratios_forest(
    model: CoxPHFitter,
    ax: Axes | None = None,
    title: str = "Forest Plot des Hazard Ratios (Modèle de Cox)",
) -> Axes:
    """Trace un Forest Plot des Hazard Ratios avec leurs intervalles de confiance à 95%.

    Args:
        model: Instance ajustée de CoxPHFitter.
        ax: Axe Matplotlib cible.
        title: Titre du graphique.

    Returns:
        Axes: L'axe Matplotlib contenant le Forest Plot.
    """
    if model.summary is None or model.covariate_names_ is None:
        raise RuntimeError("Le modèle doit être ajusté avec fit().")

    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3.5, len(model.covariate_names_) * 0.9)))

    summary = model.summary
    names = model.covariate_names_
    y_pos = np.arange(len(names))

    hrs = summary["exp(coef)"].to_numpy()
    conf_pct = int(round((1.0 - model.alpha) * 100))
    lowers = summary[f"exp(coef) lower {conf_pct}%"].to_numpy()
    uppers = summary[f"exp(coef) upper {conf_pct}%"].to_numpy()

    # Intervalles d'erreur horizontaux
    xerr_lower = hrs - lowers
    xerr_upper = uppers - hrs

    # Ligne verticale de référence HR = 1 (aucun effet)
    ax.axvline(x=1.0, color="#888888", linestyle="--", linewidth=1.5, zorder=1)

    # Barres d'erreur des Hazard Ratios
    ax.errorbar(
        hrs,
        y_pos,
        xerr=[xerr_lower, xerr_upper],
        fmt="s",
        color="#2b5c8f",
        ecolor="#2b5c8f",
        elinewidth=2.0,
        capsize=4,
        capthick=1.5,
        markersize=7,
        zorder=3,
        label="Hazard Ratio et IC 95%",
    )

    # Ajout du texte numérique [HR (IC)] à côté de chaque point
    for idx, (hr_val, low_val, up_val, p_val) in enumerate(
        zip(hrs, lowers, uppers, summary["p"], strict=False)
    ):
        p_text = "p<0.001" if p_val < 0.001 else f"p={p_val:.3f}"
        ax.text(
            max(uppers) * 1.08,
            idx,
            f"HR = {hr_val:.2f} [{low_val:.2f} ; {up_val:.2f}] ({p_text})",
            verticalalignment="center",
            fontsize=9.5,
            fontweight="medium",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=10.5)
    ax.invert_yaxis()  # Première covariable en haut
    ax.set_xlabel("Hazard Ratio (échelle log recommandée)", fontsize=11)
    ax.set_xscale("log")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5, which="both")

    # Annotations protecteur vs risque
    ax.text(
        0.35,
        -0.12,
        "← Effet protecteur (HR < 1)",
        transform=ax.transAxes,
        color="#2ca02c",
        fontsize=9,
        fontweight="bold",
    )
    ax.text(
        0.65,
        -0.12,
        "Facteur de risque (HR > 1) →",
        transform=ax.transAxes,
        color="#d62728",
        fontsize=9,
        fontweight="bold",
    )

    return ax
