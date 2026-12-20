"""Tests unitaires pour les fonctions graphiques de plots.py."""

import matplotlib

matplotlib.use("Agg")  # Mode sans affichage pour tests CI/serveur
import matplotlib.pyplot as plt
import pytest

from cox_km.cox_ph import CoxPHFitter
from cox_km.data_generators import generate_clinical_trial_data
from cox_km.kaplan_meier import KaplanMeierEstimator, log_rank_test
from cox_km.plots import (
    plot_hazard_ratios_forest,
    plot_kaplan_meier,
    plot_survival_comparison,
)


def test_plot_kaplan_meier_generates_axes():
    """Vérifie le tracé d'une courbe de Kaplan-Meier unique."""
    df, _ = generate_clinical_trial_data(n_samples=50, seed=42)
    km = KaplanMeierEstimator()
    km.fit(df["duration"], df["event"])

    ax = plot_kaplan_meier(km)
    assert ax is not None
    assert ax.get_ylabel() == "Probabilité de survie S(t)"
    plt.close("all")


def test_plot_survival_comparison_with_logrank():
    """Vérifie la comparaison de courbes de survie avec annotation du Log-Rank."""
    df, _ = generate_clinical_trial_data(n_samples=80, seed=42)
    group_0 = df[df["treatment"] == 0]
    group_1 = df[df["treatment"] == 1]

    km0 = KaplanMeierEstimator().fit(group_0["duration"], group_0["event"])
    km1 = KaplanMeierEstimator().fit(group_1["duration"], group_1["event"])

    lr = log_rank_test(
        group_0["duration"],
        group_0["event"],
        group_1["duration"],
        group_1["event"],
    )

    ax = plot_survival_comparison(
        estimators={"Placebo": km0, "Nouveau Traitement": km1},
        logrank_result=lr,
    )
    assert ax is not None
    plt.close("all")


def test_plot_hazard_ratios_forest():
    """Vérifie le tracé du Forest Plot des Hazard Ratios du modèle de Cox."""
    df, _ = generate_clinical_trial_data(n_samples=80, seed=42)
    cph = CoxPHFitter()
    cph.fit(df, duration_col="duration", event_col="event", formula=["treatment", "age_centered"])

    ax = plot_hazard_ratios_forest(cph)
    assert ax is not None
    assert ax.get_xscale() == "log"
    plt.close("all")


def test_plot_unfitted_errors():
    """Vérifie que tracer un modèle non ajusté lève une erreur explicite."""
    km = KaplanMeierEstimator()
    with pytest.raises(RuntimeError, match="ajusté"):
        plot_kaplan_meier(km)

    cph = CoxPHFitter()
    with pytest.raises(RuntimeError, match="ajusté"):
        plot_hazard_ratios_forest(cph)
