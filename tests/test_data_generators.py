"""Tests unitaires pour les générateurs de données synthétiques de survie."""

import numpy as np
import pytest

from cox_km.data_generators import (
    generate_clinical_trial_data,
    generate_industrial_reliability_data,
    simulate_cox_weibull,
)


def test_simulate_cox_weibull_shapes_and_values():
    """Vérifie que simulate_cox_weibull génère des durées positives et des événements binaires."""
    rng = np.random.default_rng(42)
    n = 100
    x = rng.normal(size=(n, 2))
    beta = np.array([0.5, -0.3])

    durations, events = simulate_cox_weibull(
        x_matrix=x,
        beta=beta,
        weibull_scale=0.01,
        weibull_shape=1.2,
        max_followup=24.0,
        random_censor_rate=0.1,
        random_state=rng,
    )

    assert len(durations) == n
    assert len(events) == n
    assert np.all(durations > 0)
    assert np.all(durations <= 24.0 + 1e-9)
    assert set(np.unique(events)).issubset({0, 1})
    assert 0 < events.mean() < 1.0


def test_generate_clinical_trial_data():
    """Vérifie la cohérence du jeu de données clinique médical."""
    n_samples = 200
    df, meta = generate_clinical_trial_data(n_samples=n_samples, seed=42)

    assert len(df) == n_samples
    expected_cols = {
        "patient_id",
        "treatment",
        "age",
        "age_centered",
        "tumor_stage",
        "duration",
        "event",
    }
    assert expected_cols.issubset(df.columns)
    assert df["duration"].min() > 0
    assert df["duration"].max() <= 36.0
    assert set(df["event"].unique()).issubset({0, 1})

    # Taux de censure réaliste entre 15% et 60%
    censor_rate = 1.0 - df["event"].mean()
    assert 0.15 <= censor_rate <= 0.60
    assert np.isclose(censor_rate, meta.censoring_rate)

    # Vérification des métadonnées
    assert "treatment" in meta.true_beta
    assert meta.true_hazard_ratios["treatment"] == pytest.approx(0.50, rel=1e-3)


def test_generate_industrial_reliability_data():
    """Vérifie la cohérence du jeu de données industriel."""
    n_samples = 250
    df, meta = generate_industrial_reliability_data(n_samples=n_samples, seed=123)

    assert len(df) == n_samples
    expected_cols = {
        "machine_id",
        "stress_level",
        "temperature_celsius",
        "temp_centered",
        "synthetic_lubricant",
        "duration_hours",
        "event",
    }
    assert expected_cols.issubset(df.columns)
    assert df["duration_hours"].min() > 0
    assert df["duration_hours"].max() <= 1000.0 + 1e-9
    assert set(df["event"].unique()).issubset({0, 1})

    # Taux de censure réaliste
    censor_rate = 1.0 - df["event"].mean()
    assert 0.10 <= censor_rate <= 0.60
    assert np.isclose(censor_rate, meta.censoring_rate)

    # Vérification des métadonnées
    assert meta.true_hazard_ratios["synthetic_lubricant"] == pytest.approx(0.45, rel=1e-3)


def test_reproducibility():
    """Vérifie que la graine aléatoire garantit une stricte reproductibilité."""
    df1, _ = generate_clinical_trial_data(n_samples=50, seed=999)
    df2, _ = generate_clinical_trial_data(n_samples=50, seed=999)
    pd_testing = pytest.importorskip("pandas.testing")
    pd_testing.assert_frame_equal(df1, df2)
