"""Tests de validation croisée pour Kaplan-Meier et Log-Rank contre lifelines."""

import numpy as np
import pytest
from lifelines import KaplanMeierFitter as LifelinesKMF
from lifelines.statistics import logrank_test as lifelines_logrank

from cox_km.data_generators import generate_clinical_trial_data
from cox_km.kaplan_meier import KaplanMeierEstimator, log_rank_test


def test_kaplan_meier_simple_toy_example():
    """Vérifie le calcul manuel pas à pas sur un exemple simple d'école."""
    # 5 sujets :
    # t=2: event (n=5, d=1 -> p=4/5=0.8, S=0.8)
    # t=3: censor (n=4, d=0 -> p=1, S=0.8)
    # t=5: event (n=3, d=1 -> p=2/3, S=0.8*(2/3) ≈ 0.5333)
    # t=7: event (n=2, d=1 -> p=1/2, S=0.5333*0.5 ≈ 0.2667)
    # t=8: censor (n=1, d=0 -> p=1, S=0.2667)
    durations = [2.0, 3.0, 5.0, 7.0, 8.0]
    events = [1, 0, 1, 1, 0]

    km = KaplanMeierEstimator(conf_type="linear")
    km.fit(durations, events)

    assert km.predict(0.0) == 1.0
    assert km.predict(1.0) == 1.0
    assert km.predict(2.0) == pytest.approx(0.8, rel=1e-5)
    assert km.predict(3.0) == pytest.approx(0.8, rel=1e-5)
    assert km.predict(4.0) == pytest.approx(0.8, rel=1e-5)
    assert km.predict(5.0) == pytest.approx(0.8 * (2.0 / 3.0), rel=1e-5)
    assert km.predict(7.0) == pytest.approx(0.8 * (2.0 / 3.0) * 0.5, rel=1e-5)
    assert km.predict(10.0) == pytest.approx(0.8 * (2.0 / 3.0) * 0.5, rel=1e-5)


def test_kaplan_meier_cross_validation_lifelines():
    """Validation croisée stricte des probabilités de survie et IC contre lifelines."""
    df, _ = generate_clinical_trial_data(n_samples=200, seed=42)

    # 1. Notre implémentation didactique
    our_km = KaplanMeierEstimator(alpha=0.05, conf_type="log-log")
    our_km.fit(df["duration"], df["event"], label="KM")

    # 2. Estimateur de référence lifelines
    ll_km = LifelinesKMF(alpha=0.05)
    ll_km.fit(df["duration"], df["event"], label="KM")

    # Comparaison sur une grille de temps
    test_times = np.linspace(0.5, 35.0, 50)
    our_preds = our_km.predict(test_times)
    ll_preds = ll_km.predict(test_times).to_numpy()

    # Tolérance numérique stricte < 1e-5
    np.testing.assert_allclose(our_preds, ll_preds, atol=1e-5)

    # Vérification aux temps d'événements observés
    event_times = df.loc[df["event"] == 1, "duration"].sort_values().unique()
    for t in event_times[::5]:
        our_s = our_km.predict(t)
        ll_s = float(ll_km.predict(t))
        assert our_s == pytest.approx(ll_s, abs=1e-5)

    # Vérification des intervalles de confiance log-log aux temps communs
    common_table = our_km.survival_table_.set_index("time")
    ll_ci = ll_km.confidence_interval_

    # Comparer les bornes aux temps où lifelines a calculé l'IC
    for t in common_table.index:
        if t > 0 and t in ll_ci.index:
            our_low = common_table.loc[t, "ci_loglog_lower"]
            our_high = common_table.loc[t, "ci_loglog_upper"]
            ll_low = ll_ci.loc[t, "KM_lower_0.95"]
            ll_high = ll_ci.loc[t, "KM_upper_0.95"]

            assert our_low == pytest.approx(ll_low, abs=1e-4)
            assert our_high == pytest.approx(ll_high, abs=1e-4)


def test_log_rank_test_cross_validation_lifelines():
    """Validation croisée du test du Log-Rank contre lifelines.statistics.logrank_test."""
    df, _ = generate_clinical_trial_data(n_samples=250, seed=42)

    group_a = df[df["treatment"] == 0]
    group_b = df[df["treatment"] == 1]

    # Notre test
    our_res = log_rank_test(
        durations_A=group_a["duration"],
        events_A=group_a["event"],
        durations_B=group_b["duration"],
        events_B=group_b["event"],
    )

    # Test de référence lifelines
    ll_res = lifelines_logrank(
        durations_A=group_a["duration"],
        durations_B=group_b["duration"],
        event_observed_A=group_a["event"],
        event_observed_B=group_b["event"],
    )

    # Vérification de la statistique du test χ² et de la p-valeur
    assert our_res.test_statistic == pytest.approx(ll_res.test_statistic, rel=1e-4)
    assert our_res.p_value == pytest.approx(ll_res.p_value, rel=1e-4)
    assert our_res.p_value < 0.05  # Le traitement a un effet protecteur significatif


def test_kaplan_meier_errors():
    """Vérifie la gestion des entrées invalides."""
    with pytest.raises(ValueError, match="alpha"):
        KaplanMeierEstimator(alpha=1.5)

    with pytest.raises(ValueError, match="conf_type"):
        KaplanMeierEstimator(conf_type="invalid")

    km = KaplanMeierEstimator()
    with pytest.raises(RuntimeError, match="fit"):
        km.predict(5.0)

    with pytest.raises(ValueError, match="longueur"):
        km.fit([1, 2], [1])

    with pytest.raises(ValueError, match="strictement positives"):
        km.fit([-1, 2], [1, 1])

    with pytest.raises(ValueError, match="0 .* ou 1"):
        km.fit([1, 2], [1, 2])
