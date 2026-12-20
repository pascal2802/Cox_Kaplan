"""Tests de validation croisée pour le modèle de Cox PH contre lifelines."""

import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter as LifelinesCPH

from cox_km.cox_ph import CoxPHFitter
from cox_km.data_generators import (
    generate_clinical_trial_data,
    generate_industrial_reliability_data,
)


def test_cox_ph_clinical_trial_cross_validation_lifelines():
    """Validation croisée stricte sur le jeu de données clinique médical contre lifelines."""
    df, meta = generate_clinical_trial_data(n_samples=250, seed=42)
    covariates = ["treatment", "age_centered", "tumor_stage"]

    # 1. Notre modèle didactique
    our_cph = CoxPHFitter(alpha=0.05, tol=1e-7)
    our_cph.fit(
        df=df,
        duration_col="duration",
        event_col="event",
        formula=covariates,
    )

    # 2. Modèle de référence lifelines
    ll_cph = LifelinesCPH(alpha=0.05)
    ll_cph.fit(
        df[["duration", "event", *covariates]],
        duration_col="duration",
        event_col="event",
    )

    assert our_cph.converged_ is True

    # Comparaison des coefficients β̂
    for cov in covariates:
        our_coef = our_cph.summary.loc[cov, "coef"]
        ll_coef = ll_cph.summary.loc[cov, "coef"]
        assert our_coef == pytest.approx(ll_coef, abs=5e-4)

        # Comparaison des Hazard Ratios exp(β̂)
        our_hr = our_cph.summary.loc[cov, "exp(coef)"]
        ll_hr = ll_cph.summary.loc[cov, "exp(coef)"]
        assert our_hr == pytest.approx(ll_hr, abs=5e-4)

        # Comparaison des erreurs-types se(β̂)
        our_se = our_cph.summary.loc[cov, "se(coef)"]
        ll_se = ll_cph.summary.loc[cov, "se(coef)"]
        assert our_se == pytest.approx(ll_se, abs=5e-4)

        # Comparaison des intervalles de confiance à 95% du Hazard Ratio
        our_hr_lower = our_cph.summary.loc[cov, "exp(coef) lower 95%"]
        our_hr_upper = our_cph.summary.loc[cov, "exp(coef) upper 95%"]
        ll_hr_lower = ll_cph.summary.loc[cov, "exp(coef) lower 95%"]
        ll_hr_upper = ll_cph.summary.loc[cov, "exp(coef) upper 95%"]
        assert our_hr_lower == pytest.approx(ll_hr_lower, abs=1e-3)
        assert our_hr_upper == pytest.approx(ll_hr_upper, abs=1e-3)

    # Comparaison de la log-vraisemblance partielle (tolérance relative < 0.1%)
    assert our_cph.log_likelihood_ == pytest.approx(ll_cph.log_likelihood_, rel=1e-3)

    # Vérification que le Hazard Ratio du traitement est protecteur (HR < 1)
    # et proche de la vérité terrain théorique (0.50)
    hr_treatment = our_cph.summary.loc[covariates[0], "exp(coef)"]
    assert hr_treatment < 0.75
    true_hr = meta.true_hazard_ratios["treatment"]
    assert (
        np.abs(np.log(hr_treatment) - np.log(true_hr))
        < 2.0 * our_cph.summary.loc["treatment", "se(coef)"]
    )


def test_cox_ph_industrial_reliability_cross_validation_lifelines():
    """Validation croisée stricte sur le jeu de données industriel contre lifelines."""
    df, meta = generate_industrial_reliability_data(n_samples=300, seed=123)
    covariates = ["stress_level", "temp_centered", "synthetic_lubricant"]

    our_cph = CoxPHFitter(alpha=0.05)
    our_cph.fit(
        df=df,
        duration_col="duration_hours",
        event_col="event",
        formula=covariates,
    )

    ll_cph = LifelinesCPH(alpha=0.05)
    ll_cph.fit(
        df[["duration_hours", "event", *covariates]],
        duration_col="duration_hours",
        event_col="event",
    )

    assert our_cph.converged_ is True

    for cov in covariates:
        our_coef = our_cph.summary.loc[cov, "coef"]
        ll_coef = ll_cph.summary.loc[cov, "coef"]
        assert our_coef == pytest.approx(ll_coef, abs=5e-4)

        our_hr = our_cph.summary.loc[cov, "exp(coef)"]
        ll_hr = ll_cph.summary.loc[cov, "exp(coef)"]
        assert our_hr == pytest.approx(ll_hr, abs=5e-4)

        our_se = our_cph.summary.loc[cov, "se(coef)"]
        ll_se = ll_cph.summary.loc[cov, "se(coef)"]
        assert our_se == pytest.approx(ll_se, abs=5e-4)

    # Vérifier l'effet protecteur du lubrifiant synthétique (HR < 1)
    hr_lub = our_cph.summary.loc["synthetic_lubricant", "exp(coef)"]
    assert hr_lub < 0.70


def test_cox_ph_prediction_functions():
    """Vérifie le calcul du risque relatif et des courbes de survie individuelles prédites."""
    df, _ = generate_clinical_trial_data(n_samples=100, seed=42)
    cph = CoxPHFitter()
    cph.fit(df, duration_col="duration", event_col="event", formula=["treatment", "age_centered"])

    new_patients = pd.DataFrame(
        {
            "treatment": [0, 1],
            "age_centered": [0.0, 0.0],
        }
    )

    hazards = cph.predict_partial_hazard(new_patients)
    assert len(hazards) == 2
    # Le patient avec traitement=1 doit avoir un risque relatif inférieur au patient sous placebo
    assert hazards[1] < hazards[0]

    surv_df = cph.predict_survival_function(new_patients)
    assert surv_df.shape[1] == 2
    # La courbe de survie du patient traité doit être au-dessus du patient non traité
    assert np.all(surv_df["subject_1"] >= surv_df["subject_0"] - 1e-10)


def test_cox_ph_errors():
    """Vérifie les levées d'erreurs pour données invalides."""
    df = pd.DataFrame({"time": [1, 2], "event": [1, 0], "x": [0, 1]})
    cph = CoxPHFitter()

    with pytest.raises(KeyError, match="doivent être présentes"):
        cph.fit(df, duration_col="absente", event_col="event")

    with pytest.raises(ValueError, match="covariable"):
        cph.fit(df, duration_col="time", event_col="event", formula=[])

    with pytest.raises(RuntimeError, match="ajusté"):
        cph.predict_partial_hazard(df)
