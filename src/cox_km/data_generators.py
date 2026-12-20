"""Générateurs de données synthétiques de survie pour l'analyse de Kaplan-Meier et de Cox.

Ce module implémente la méthode d'inversion de la fonction de hasard cumulé sous
l'hypothèse des risques proportionnels de Cox (Bender, Augustin & Blettner, 2005).

Formule fondamentale
--------------------
Pour un modèle de Cox : λ(t | X) = λ₀(t) * exp(Xβ)
avec un risque de base de Weibull : λ₀(t) = λ * ρ * t^(ρ - 1)
La fonction de hasard cumulé de base est : Λ₀(t) = λ * t^ρ
Le temps d'événement théorique T pour une variable uniforme U ~ U(0, 1) est :

    T = ( -log(U) / (λ * exp(Xβ)) )^(1 / ρ)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimulationMetadata:
    """Métadonnées associées à une simulation de données de survie.

    Attributes:
        true_beta: Dictionnaire des vrais coefficients β théoriques.
        true_hazard_ratios: Dictionnaire des vrais Hazard Ratios théoriques exp(β).
        baseline_weibull_scale: Paramètre d'échelle λ de la loi de base.
        baseline_weibull_shape: Paramètre de forme ρ de la loi de base.
        censoring_rate: Pourcentage d'individus censurés dans l'échantillon généré.
        description: Descriptif métier du jeu de données.
    """

    true_beta: dict[str, float]
    true_hazard_ratios: dict[str, float]
    baseline_weibull_scale: float
    baseline_weibull_shape: float
    censoring_rate: float
    description: str


def simulate_cox_weibull(
    x_matrix: np.ndarray,
    beta: np.ndarray,
    weibull_scale: float = 0.01,
    weibull_shape: float = 1.2,
    max_followup: float = 36.0,
    random_censor_rate: float = 0.15,
    random_state: int | np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simule des temps d'événement et indicateurs de censure selon un modèle de Cox Weibull.

    Args:
        x_matrix: Matrice des covariables (n_samples, n_features).
        beta: Vecteur des coefficients du modèle de Cox (n_features,).
        weibull_scale: Paramètre d'échelle λ > 0 de la distribution de base.
        weibull_shape: Paramètre de forme ρ > 0 de la distribution de base.
            - ρ = 1 correspond à une loi exponentielle (taux de risque constant).
            - ρ > 1 correspond à un risque augmentant avec le temps (usure, vieillissement).
            - ρ < 1 correspond à un risque diminuant avec le temps.
        max_followup: Temps maximal de suivi (censure administrative T_max).
        random_censor_rate: Intensité de la censure aléatoire (perdus de vue / maintenance).
        random_state: Graine aléatoire ou générateur NumPy pour reproductibilité.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - durations: Temps observés Y = min(T, C_admin, C_alea).
            - events: Indicateur d'événement observed (1 si T <= C, 0 sinon).
    """
    rng = np.random.default_rng(random_state)
    n_samples = x_matrix.shape[0]

    # 1. Calcul du terme de risque relatif exp(Xβ)
    linear_predictor = x_matrix @ beta
    hazard_ratio_multiplier = np.exp(linear_predictor)

    # 2. Tirage d'une variable uniforme U ~ U(0, 1)
    # Pour éviter log(0), on tronque très légèrement U au dessus de 0
    u = rng.uniform(1e-10, 1.0, size=n_samples)

    # 3. Inversion de la fonction de hasard cumulé :
    # T = (-log(U) / (λ * exp(Xβ)))^(1/ρ)
    event_times = (-np.log(u) / (weibull_scale * hazard_ratio_multiplier)) ** (1.0 / weibull_shape)

    # 4. Simulation de la censure
    # Censure aléatoire (modélisée par une loi exponentielle ou uniforme)
    if random_censor_rate > 0:
        censor_scale = max_followup / (random_censor_rate * 2.5)
        random_censor_times = rng.exponential(scale=censor_scale, size=n_samples)
    else:
        random_censor_times = np.full(n_samples, np.inf)

    # Temps de censure total = min(censure aléatoire, censure administrative)
    censor_times = np.minimum(random_censor_times, max_followup)

    # 5. Variable observée : Y = min(T, C), δ = I(T <= C)
    observed_durations = np.minimum(event_times, censor_times)
    observed_events = (event_times <= censor_times).astype(int)

    return observed_durations, observed_events


def generate_clinical_trial_data(
    n_samples: int = 250,
    seed: int = 42,
) -> tuple[pd.DataFrame, SimulationMetadata]:
    """Génère une cohorte synthétique d'essai clinique en oncologie.

    Scénario métier :
    -----------------
    Comparaison d'un nouveau traitement anticancéreux (treatment=1) par rapport
    au standard de soins (treatment=0) chez des patients atteints de cancer.
    Covariables :
    - treatment : binaire (0: Standard, 1: Nouveau) -> HR théorique = 0.50 (protection forte)
    - age_centered : âge centré à 60 ans (/10 ans) -> HR théorique = 1.40 (+40% par dizaine)
    - tumor_stage : stade tumoral (1, 2, 3) -> HR théorique = 1.60 (+60% par stade)

    Args:
        n_samples: Nombre de patients (défaut: 250).
        seed: Graine aléatoire pour reproductibilité.

    Returns:
        tuple[pd.DataFrame, SimulationMetadata]:
            - DataFrame contenant [patient_id, treatment, age, age_centered,
              tumor_stage, duration, event]
            - Métadonnées contenant les vrais coefficients et Hazard Ratios théoriques.
    """
    rng = np.random.default_rng(seed)

    # Covariables
    treatment = rng.binomial(n=1, p=0.5, size=n_samples)
    age = rng.normal(loc=61.0, scale=10.0, size=n_samples).round(1)
    age_centered = (age - 60.0) / 10.0
    tumor_stage = rng.choice([1, 2, 3], p=[0.35, 0.40, 0.25], size=n_samples)

    # Coefficients théoriques log-hazard β :
    # HR(treatment) = 0.50 => β_treat = log(0.50) ≈ -0.6931
    # HR(age_centered) = 1.40 => β_age = log(1.40) ≈ 0.3365
    # HR(tumor_stage) = 1.60 => β_stage = log(1.60) ≈ 0.4700
    true_beta = {
        "treatment": -0.693147,
        "age_centered": 0.336472,
        "tumor_stage": 0.470004,
    }
    true_hr = {k: float(np.exp(v)) for k, v in true_beta.items()}

    x_mat = np.column_stack([treatment, age_centered, tumor_stage])
    beta_vec = np.array(
        [true_beta["treatment"], true_beta["age_centered"], true_beta["tumor_stage"]]
    )

    # Paramètres de Weibull : suivi sur 36 mois
    weibull_scale = 0.02
    weibull_shape = 1.2
    max_followup = 36.0  # 3 ans de suivi clinique

    durations, events = simulate_cox_weibull(
        x_matrix=x_mat,
        beta=beta_vec,
        weibull_scale=weibull_scale,
        weibull_shape=weibull_shape,
        max_followup=max_followup,
        random_censor_rate=0.20,
        random_state=rng,
    )

    df = pd.DataFrame(
        {
            "patient_id": np.arange(1, n_samples + 1),
            "treatment": treatment,
            "age": age,
            "age_centered": age_centered,
            "tumor_stage": tumor_stage,
            "duration": np.round(durations, 2),
            "event": events,
        }
    )

    censoring_rate = float(1.0 - events.mean())

    metadata = SimulationMetadata(
        true_beta=true_beta,
        true_hazard_ratios=true_hr,
        baseline_weibull_scale=weibull_scale,
        baseline_weibull_shape=weibull_shape,
        censoring_rate=censoring_rate,
        description=(
            "Essai clinique oncologique : efficacité du traitement, "
            "impact de l'âge et du stade tumoral."
        ),
    )

    return df, metadata


def generate_industrial_reliability_data(
    n_samples: int = 300,
    seed: int = 123,
) -> tuple[pd.DataFrame, SimulationMetadata]:
    """Génère une cohorte synthétique de défaillance de composants industriels (turbomachines).

    Scénario métier :
    -----------------
    Suivi de la durée de vie (en heures de fonctionnement) de roulements à billes
    soumis à des contraintes opérationnelles variables.
    Covariables :
    - stress_level : niveau de charge mécanique (centré réduit) -> HR = 1.80
    - temperature_celsius : température de fonctionnement -> HR = 1.50 par 10°C
    - synthetic_lubricant : lubrifiant synthétique (1) vs minéral (0) -> HR = 0.45 (-55%)

    Args:
        n_samples: Nombre d'équipements suivis (défaut: 300).
        seed: Graine aléatoire pour reproductibilité.

    Returns:
        tuple[pd.DataFrame, SimulationMetadata]:
            - DataFrame contenant [machine_id, stress_level, temperature_celsius,
              temp_centered, synthetic_lubricant, duration_hours, event]
            - Métadonnées contenant les vrais coefficients et Hazard Ratios théoriques.
    """
    rng = np.random.default_rng(seed)

    # Covariables
    stress_level = rng.normal(loc=0.0, scale=1.0, size=n_samples).round(2)
    temp_raw = rng.normal(loc=72.0, scale=12.0, size=n_samples).round(1)
    temp_centered = (temp_raw - 70.0) / 10.0  # centré à 70°C par dizaine de degrés
    synthetic_lubricant = rng.binomial(n=1, p=0.45, size=n_samples)

    # Coefficients théoriques log-hazard β :
    # HR(stress_level) = 1.80 => β_stress = log(1.80) ≈ 0.5878
    # HR(temp_centered) = 1.50 => β_temp = log(1.50) ≈ 0.4055
    # HR(synthetic_lubricant) = 0.45 => β_lub = log(0.45) ≈ -0.7985
    true_beta = {
        "stress_level": 0.587787,
        "temp_centered": 0.405465,
        "synthetic_lubricant": -0.798508,
    }
    true_hr = {k: float(np.exp(v)) for k, v in true_beta.items()}

    x_mat = np.column_stack([stress_level, temp_centered, synthetic_lubricant])
    beta_vec = np.array(
        [
            true_beta["stress_level"],
            true_beta["temp_centered"],
            true_beta["synthetic_lubricant"],
        ]
    )

    # Paramètres de Weibull : durée en centaines d'heures (max 1000h = 10.0 unités de temps)
    # ρ = 1.5 > 1 : usure progressive (courbe en baignoire - phase de vieillissement)
    weibull_scale = 0.03
    weibull_shape = 1.5
    max_followup = 10.0  # 1000 heures (exprimées en centaines d'heures)

    durations, events = simulate_cox_weibull(
        x_matrix=x_mat,
        beta=beta_vec,
        weibull_scale=weibull_scale,
        weibull_shape=weibull_shape,
        max_followup=max_followup,
        random_censor_rate=0.18,
        random_state=rng,
    )

    # Conversion en heures réelles
    durations_hours = np.round(durations * 100.0, 1)

    df = pd.DataFrame(
        {
            "machine_id": [f"EQP-{i:04d}" for i in range(1, n_samples + 1)],
            "stress_level": stress_level,
            "temperature_celsius": temp_raw,
            "temp_centered": temp_centered,
            "synthetic_lubricant": synthetic_lubricant,
            "duration_hours": durations_hours,
            "event": events,
        }
    )

    censoring_rate = float(1.0 - events.mean())

    metadata = SimulationMetadata(
        true_beta=true_beta,
        true_hazard_ratios=true_hr,
        baseline_weibull_scale=weibull_scale,
        baseline_weibull_shape=weibull_shape,
        censoring_rate=censoring_rate,
        description=(
            "Fiabilité industrielle de roulements sous contraintes "
            "thermomécaniques et lubrification."
        ),
    )

    return df, metadata
