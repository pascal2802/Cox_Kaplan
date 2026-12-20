"""Estimateur non paramétrique de Kaplan-Meier, formule de Greenwood et test du Log-Rank.

Ce module implémente de manière didactique et pas à pas :
1. La décomposition de la table de survie (at-risk, events, censored).
2. La probabilité conditionnelle et la fonction de survie S(t) = ∏ (1 - d_i / n_i).
3. La formule de Greenwood pour la variance asymptotique de S(t).
4. Les intervalles de confiance à (1 - α)% (linéaire et transformation log-log).
5. Le test du Log-Rank (Mantel-Cox) comparant deux fonctions de survie.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class LogRankResult:
    """Résultat du test du Log-Rank comparant deux groupes.

    Attributes:
        test_statistic: Statistique du test χ² (1 degré de liberté).
        p_value: Valeur p associée sous H₀ : S_A(t) = S_B(t).
        degrees_of_freedom: Nombre de degrés de liberté (1 pour 2 groupes).
        observed_A: Nombre total d'événements observés dans le groupe A.
        expected_A: Nombre total d'événements attendus dans le groupe A sous H₀.
        observed_B: Nombre total d'événements observés dans le groupe B.
        expected_B: Nombre total d'événements attendus dans le groupe B sous H₀.
    """

    test_statistic: float
    p_value: float
    degrees_of_freedom: int
    observed_A: float
    expected_A: float
    observed_B: float
    expected_B: float


class KaplanMeierEstimator:
    """Estimateur non paramétrique de Kaplan-Meier avec variance de Greenwood.

    Exemple didactique :
    --------------------
    >>> km = KaplanMeierEstimator()
    >>> km.fit(durations=[4, 5, 6, 8, 10], events=[1, 0, 1, 1, 0])
    >>> print(km.survival_table_)
    """

    def __init__(self, alpha: float = 0.05, conf_type: str = "log-log") -> None:
        """Initialise l'estimateur de Kaplan-Meier.

        Args:
            alpha: Seuil de risque pour l'intervalle de confiance (défaut: 0.05 pour 95%).
            conf_type: Type d'intervalle de confiance ('log-log' ou 'linear').
                - 'log-log' : Transformation de Kalbfleisch & Prentice bornée dans ]0, 1[.
                - 'linear' : Intervalle standard S(t) ± z * SE(S(t)).
        """
        if not (0 < alpha < 1):
            raise ValueError(f"alpha doit être compris entre 0 et 1 (reçu : {alpha})")
        if conf_type not in ("log-log", "linear"):
            raise ValueError(f"conf_type doit être 'log-log' ou 'linear' (reçu : {conf_type})")

        self.alpha = alpha
        self.conf_type = conf_type
        self.survival_table_: pd.DataFrame | None = None
        self.times_: np.ndarray | None = None
        self.survival_function_: np.ndarray | None = None
        self.confidence_interval_: pd.DataFrame | None = None
        self.median_survival_time_: float | None = None

    def fit(
        self,
        durations: np.ndarray | list[float] | pd.Series,
        events: np.ndarray | list[int] | pd.Series,
        label: str = "KM_estimate",
    ) -> KaplanMeierEstimator:
        """Ajuste l'estimateur de Kaplan-Meier sur les données de survie observées.

        Args:
            durations: Vecteur des temps observés Y_i = min(T_i, C_i) >= 0.
            events: Indicateur binaire d'événement δ_i (1 si événement observé, 0 si censuré).
            label: Nom de la courbe de survie pour les résultats.

        Returns:
            KaplanMeierEstimator: L'instance ajustée.
        """
        durations_arr = np.asarray(durations, dtype=float)
        events_arr = np.asarray(events, dtype=int)

        if len(durations_arr) != len(events_arr):
            raise ValueError("durations et events doivent avoir la même longueur.")
        if np.any(durations_arr < 0):
            raise ValueError("Toutes les durées doivent être strictement positives ou nulles.")
        if not set(np.unique(events_arr)).issubset({0, 1}):
            raise ValueError("Les événements doivent être codés par 0 (censuré) ou 1 (événement).")

        n_total = len(durations_arr)
        if n_total == 0:
            raise ValueError("L'échantillon ne peut pas être vide.")

        # 1. Identifier tous les temps uniques ordonnés
        # Les censures à un temps t surviennent immédiatement après les événements à ce même temps
        df_raw = pd.DataFrame({"time": durations_arr, "event": events_arr})

        # Regroupement par temps
        grouped = (
            df_raw.groupby("time")
            .agg(
                events_count=("event", "sum"),
                censored_count=("event", lambda s: (s == 0).sum()),
            )
            .reset_index()
            .sort_values("time")
        )

        times = grouped["time"].to_numpy()
        d_i = grouped["events_count"].to_numpy()
        c_i = grouped["censored_count"].to_numpy()

        # 2. Calcul de la population à risque n_i
        # Initialement n_1 = n_total
        # n_{i+1} = n_i - d_i - c_i
        n_i = np.zeros(len(times), dtype=int)
        current_n = n_total
        for idx in range(len(times)):
            n_i[idx] = current_n
            current_n -= d_i[idx] + c_i[idx]

        # 3. Probabilité conditionnelle de survie : p_i = 1 - (d_i / n_i)
        p_i = np.where(n_i > 0, 1.0 - (d_i / n_i), 1.0)

        # 4. Fonction de survie de Kaplan-Meier : S(t) = ∏_{t_i <= t} p_i
        # Note : si d_i == 0 à un temps où seuls des individus sont censurés,
        # p_i = 1 et S(t) ne saute pas
        survival = np.cumprod(p_i)

        # 5. Formule de Greenwood pour la variance :
        # Var(S(t)) = S(t)² * ∑_{t_j <= t, d_j > 0} [ d_j / (n_j * (n_j - d_j)) ]
        # Si n_j == d_j, le dénominateur s'annule (survie tombe à 0).
        greenwood_terms = np.zeros(len(times), dtype=float)
        valid_greenwood = (n_i > d_i) & (d_i > 0)
        greenwood_terms[valid_greenwood] = d_i[valid_greenwood] / (
            n_i[valid_greenwood] * (n_i[valid_greenwood] - d_i[valid_greenwood])
        )

        sum_greenwood = np.cumsum(greenwood_terms)
        variance = (survival**2) * sum_greenwood
        se = np.sqrt(variance)

        # 6. Intervalles de confiance à (1 - α)%
        z_score = stats.norm.ppf(1.0 - self.alpha / 2.0)

        # 6a. Intervalle linéaire classique S(t) ± z * SE(S(t)) tronqué dans [0, 1]
        ci_linear_lower = np.clip(survival - z_score * se, 0.0, 1.0)
        ci_linear_upper = np.clip(survival + z_score * se, 0.0, 1.0)

        # 6b. Intervalle log-log (Kalbfleisch & Prentice 1980, utilisé par lifelines et R)
        # W(t) = log(-log(S(t)))
        # Borne inf = S(t)^(exp(+z * sigma(t)))
        # Borne sup = S(t)^(exp(-z * sigma(t)))
        # où sigma(t) = SE(S(t)) / (S(t) * |log(S(t))|)
        ci_loglog_lower = np.zeros_like(survival)
        ci_loglog_upper = np.ones_like(survival)

        for i in range(len(survival)):
            s_val = survival[i]
            if 0.0 < s_val < 1.0 and se[i] > 0:
                denom = s_val * np.abs(np.log(s_val))
                sigma = se[i] / denom
                theta_lower = np.exp(z_score * sigma)
                theta_upper = np.exp(-z_score * sigma)
                ci_loglog_lower[i] = s_val**theta_lower
                ci_loglog_upper[i] = s_val**theta_upper
            elif s_val == 1.0:
                ci_loglog_lower[i] = 1.0
                ci_loglog_upper[i] = 1.0
            else:  # s_val == 0.0
                ci_loglog_lower[i] = 0.0
                ci_loglog_upper[i] = 0.0

        # Choix de l'IC principal selon conf_type
        if self.conf_type == "log-log":
            ci_lower = ci_loglog_lower
            ci_upper = ci_loglog_upper
        else:
            ci_lower = ci_linear_lower
            ci_upper = ci_linear_upper

        # 7. Construction du tableau de synthèse didactique complet
        # On insère le point initial t=0 avec S(0)=1
        table_records = [
            {
                "time": 0.0,
                "n_at_risk": n_total,
                "events": 0,
                "censored": 0,
                "p_conditionnelle": 1.0,
                "survival": 1.0,
                "greenwood_term": 0.0,
                "sum_greenwood": 0.0,
                "variance": 0.0,
                "se": 0.0,
                "ci_lower": 1.0,
                "ci_upper": 1.0,
                "ci_linear_lower": 1.0,
                "ci_linear_upper": 1.0,
                "ci_loglog_lower": 1.0,
                "ci_loglog_upper": 1.0,
            }
        ]

        for i in range(len(times)):
            table_records.append(
                {
                    "time": float(times[i]),
                    "n_at_risk": int(n_i[i]),
                    "events": int(d_i[i]),
                    "censored": int(c_i[i]),
                    "p_conditionnelle": float(p_i[i]),
                    "survival": float(survival[i]),
                    "greenwood_term": float(greenwood_terms[i]),
                    "sum_greenwood": float(sum_greenwood[i]),
                    "variance": float(variance[i]),
                    "se": float(se[i]),
                    "ci_lower": float(ci_lower[i]),
                    "ci_upper": float(ci_upper[i]),
                    "ci_linear_lower": float(ci_linear_lower[i]),
                    "ci_linear_upper": float(ci_linear_upper[i]),
                    "ci_loglog_lower": float(ci_loglog_lower[i]),
                    "ci_loglog_upper": float(ci_loglog_upper[i]),
                }
            )

        self.survival_table_ = pd.DataFrame(table_records)
        self.times_ = self.survival_table_["time"].to_numpy()
        self.survival_function_ = self.survival_table_["survival"].to_numpy()

        self.confidence_interval_ = pd.DataFrame(
            {
                f"{label}_lower_{1 - self.alpha:.2f}": self.survival_table_["ci_lower"],
                f"{label}_upper_{1 - self.alpha:.2f}": self.survival_table_["ci_upper"],
            },
            index=self.times_,
        )

        # 8. Calcul de la médiane de survie (premier t où S(t) <= 0.5)
        median_idx = np.where(self.survival_function_ <= 0.5)[0]
        if len(median_idx) > 0:
            self.median_survival_time_ = float(self.times_[median_idx[0]])
        else:
            self.median_survival_time_ = np.nan

        return self

    def predict(self, times: float | list[float] | np.ndarray) -> np.ndarray:
        """Évalue la probabilité de survie S(t) aux temps demandés (fonction en escalier).

        Args:
            times: Temps où évaluer la fonction de survie S(t).

        Returns:
            np.ndarray: Probabilités de survie S(t) correspondantes.
        """
        if self.survival_table_ is None:
            raise RuntimeError(
                "L'estimateur doit être ajusté avec fit() avant d'appeler predict()."
            )

        eval_times = np.asarray(times, dtype=float)
        scalar_input = eval_times.ndim == 0
        eval_times = np.atleast_1d(eval_times)

        # La fonction de survie est une fonction en escalier continue à droite
        # Pour chaque t demandé, S(t) = S(t_k) où t_k est le plus grand temps <= t
        results = np.ones(len(eval_times), dtype=float)
        for idx, t_query in enumerate(eval_times):
            if t_query < 0:
                results[idx] = 1.0
            else:
                idx_step = np.searchsorted(self.times_, t_query, side="right") - 1
                if idx_step >= 0:
                    results[idx] = self.survival_function_[idx_step]
                else:
                    results[idx] = 1.0

        return float(results[0]) if scalar_input else results


def log_rank_test(
    durations_A: np.ndarray | list[float] | pd.Series,
    events_A: np.ndarray | list[int] | pd.Series,
    durations_B: np.ndarray | list[float] | pd.Series,
    events_B: np.ndarray | list[int] | pd.Series,
) -> LogRankResult:
    """Effectue le test du Log-Rank (Mantel-Cox) comparant deux groupes de survie.

    Hypothèses
    ----------
    - H₀ : Les fonctions de survie des deux groupes sont identiques (S_A(t) = S_B(t)).
    - H₁ : Les fonctions de survie diffèrent.

    Méthode
    -------
    À chaque temps unique d'événement t_i où d_i = d_1i + d_2i > 0 :

    - Espérance sous H₀ dans le groupe 1 : E_1i = n_1i * (d_i / n_i)
    - Variance sous loi hypergéométrique :
      V_1i = (n_1i * n_2i * d_i * (n_i - d_i)) / (n_i² * (n_i - 1))

    Statistique de test :
    χ² = (∑ (d_1i - E_1i))² / (∑ V_1i) ~ χ²(1 degré de liberté)

    Args:
        durations_A: Durées observées dans le groupe A.
        events_A: Indicateurs d'événements dans le groupe A.
        durations_B: Durées observées dans le groupe B.
        events_B: Indicateurs d'événements dans le groupe B.

    Returns:
        LogRankResult: Statistique χ², p-valeur, événements observés et attendus.
    """
    df_a = pd.DataFrame(
        {
            "time": np.asarray(durations_A, dtype=float),
            "event": np.asarray(events_A, dtype=int),
            "group": "A",
        }
    )
    df_b = pd.DataFrame(
        {
            "time": np.asarray(durations_B, dtype=float),
            "event": np.asarray(events_B, dtype=int),
            "group": "B",
        }
    )

    df_pooled = pd.concat([df_a, df_b], ignore_index=True)

    # Identifier tous les temps uniques d'événements (d_i > 0)
    event_times = np.sort(df_pooled.loc[df_pooled["event"] == 1, "time"].unique())

    if len(event_times) == 0:
        raise ValueError("Aucun événement observé dans les deux groupes.")

    total_observed_A = 0.0
    total_expected_A = 0.0
    total_observed_B = 0.0
    total_expected_B = 0.0
    total_variance_A = 0.0

    for t in event_times:
        # Population à risque au temps t (durée >= t)
        at_risk_A = (df_a["time"] >= t).sum()
        at_risk_B = (df_b["time"] >= t).sum()
        n_t = at_risk_A + at_risk_B

        # Événements observés exactement au temps t
        events_t_A = ((df_a["time"] == t) & (df_a["event"] == 1)).sum()
        events_t_B = ((df_b["time"] == t) & (df_b["event"] == 1)).sum()
        d_t = events_t_A + events_t_B

        if n_t <= 1 or d_t == 0:
            continue

        # Espérance sous H₀
        e_t_A = at_risk_A * (d_t / n_t)
        e_t_B = at_risk_B * (d_t / n_t)

        # Variance hypergéométrique
        v_t_A = (at_risk_A * at_risk_B * d_t * (n_t - d_t)) / ((n_t**2) * (n_t - 1))

        total_observed_A += events_t_A
        total_expected_A += e_t_A
        total_observed_B += events_t_B
        total_expected_B += e_t_B
        total_variance_A += v_t_A

    if total_variance_A <= 0:
        return LogRankResult(
            test_statistic=0.0,
            p_value=1.0,
            degrees_of_freedom=1,
            observed_A=total_observed_A,
            expected_A=total_expected_A,
            observed_B=total_observed_B,
            expected_B=total_expected_B,
        )

    # Statistique de test χ²
    u_a = total_observed_A - total_expected_A
    chi2_stat = (u_a**2) / total_variance_A
    p_val = stats.chi2.sf(chi2_stat, df=1)

    return LogRankResult(
        test_statistic=float(chi2_stat),
        p_value=float(p_val),
        degrees_of_freedom=1,
        observed_A=float(total_observed_A),
        expected_A=float(total_expected_A),
        observed_B=float(total_observed_B),
        expected_B=float(total_expected_B),
    )
