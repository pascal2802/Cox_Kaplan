"""cox_km : Dépôt pédagogique d'analyse de survie (Kaplan-Meier, Greenwood, Cox PH)."""

from cox_km.cox_ph import CoxPHFitter
from cox_km.data_generators import (
    SimulationMetadata,
    generate_clinical_trial_data,
    generate_industrial_reliability_data,
    simulate_cox_weibull,
)
from cox_km.kaplan_meier import KaplanMeierEstimator, LogRankResult, log_rank_test
from cox_km.plots import (
    plot_hazard_ratios_forest,
    plot_kaplan_meier,
    plot_survival_comparison,
)

__version__ = "0.1.0"

__all__ = [
    "CoxPHFitter",
    "KaplanMeierEstimator",
    "LogRankResult",
    "SimulationMetadata",
    "generate_clinical_trial_data",
    "generate_industrial_reliability_data",
    "log_rank_test",
    "plot_hazard_ratios_forest",
    "plot_kaplan_meier",
    "plot_survival_comparison",
    "simulate_cox_weibull",
]
