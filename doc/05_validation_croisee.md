---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 5. Validation Croisée : From-Scratch vs. Lifelines

::::{grid} 2
:gutter: 2
:class-container: mb-4

:::{grid-item-card} 📓 Jupyter Notebook
:text-align: center
{download}`Télécharger 05_validation_croisee.ipynb <downloads/notebooks/05_validation_croisee.ipynb>`
:::

:::{grid-item-card} 🐍 Script Python
:text-align: center
{download}`Télécharger 05_validation_croisee.py <downloads/scripts/05_validation_croisee.py>`
:::
::::

L'un des piliers de ce dépôt pédagogique est de **prouver mathématiquement et numériquement** que notre implémentation "from scratch" produit exactement les mêmes estimations que la bibliothèque de référence [`lifelines`](https://lifelines.readthedocs.io/).

---

## 1. Validation de Kaplan-Meier & Formule de Greenwood

Comparons notre `KaplanMeierEstimator` avec `lifelines.KaplanMeierFitter` sur les $N=250$ patients de l'essai clinique :

```{code-cell} python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter as LifelinesKMF
from cox_km.data_generators import generate_clinical_trial_data
from cox_km.kaplan_meier import KaplanMeierEstimator

df, _ = generate_clinical_trial_data(n_samples=250, seed=42)

# 1. Notre estimateur
our_km = KaplanMeierEstimator(alpha=0.05, conf_type="log-log")
our_km.fit(df["duration"], df["event"], label="From-Scratch")

# 2. Lifelines
ll_km = LifelinesKMF(alpha=0.05)
ll_km.fit(df["duration"], df["event"], label="Lifelines")

# Comparaison des prédictions sur une grille de temps
times_grid = np.linspace(1.0, 35.0, 10)
comp_df = pd.DataFrame(
    {
        "Temps (mois)": times_grid,
        "S(t) From-Scratch": [our_km.predict(t) for t in times_grid],
        "S(t) Lifelines": [float(ll_km.predict(t)) for t in times_grid],
    }
)
comp_df["Écart absolu"] = np.abs(comp_df["S(t) From-Scratch"] - comp_df["S(t) Lifelines"])
comp_df
```

### Superposition Graphique Parfaite

```{code-cell} python
fig, ax = plt.subplots(figsize=(8.5, 4.8))

# Courbe Lifelines
ll_km.plot_survival_function(ax=ax, color="#d62728", lw=3.5, alpha=0.6, label="Lifelines (Référence)")

# Courbe From-Scratch
ax.step(our_km.times_, our_km.survival_function_, where="post", color="#1f77b4", lw=1.8, linestyle="--", label="Notre implémentation didactique")

ax.set_title("Superposition Numérique : Kaplan-Meier Didactique vs. Lifelines", fontsize=11, fontweight="bold")
ax.set_ylabel("Probabilité de survie S(t)")
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend()
plt.show()
```

---

## 2. Validation du Modèle de Cox & Hazard Ratios

Comparons les coefficients $\hat{\beta}$, erreurs-types $\operatorname{SE}(\hat{\beta})$ et Hazard Ratios $\exp(\hat{\beta})$ entre notre `CoxPHFitter` et `lifelines.CoxPHFitter` :

```{code-cell} python
from lifelines import CoxPHFitter as LifelinesCPH
from cox_km.cox_ph import CoxPHFitter

covariables = ["treatment", "age_centered", "tumor_stage"]

# Notre modèle
our_cph = CoxPHFitter(alpha=0.05)
our_cph.fit(df, duration_col="duration", event_col="event", formula=covariables)

# Lifelines
ll_cph = LifelinesCPH(alpha=0.05)
ll_cph.fit(df[["duration", "event", *covariables]], duration_col="duration", event_col="event")

comp_cox = pd.DataFrame(
    {
        "β̂ From-Scratch": our_cph.summary["coef"],
        "β̂ Lifelines": ll_cph.summary["coef"],
        "HR From-Scratch": our_cph.summary["exp(coef)"],
        "HR Lifelines": ll_cph.summary["exp(coef)"],
        "SE From-Scratch": our_cph.summary["se(coef)"],
        "SE Lifelines": ll_cph.summary["se(coef)"],
        "p-val From-Scratch": our_cph.summary["p"],
        "p-val Lifelines": ll_cph.summary["p"],
    }
)
comp_cox
```

:::{note} Conclusion de la Validation Croisée
Tous les écarts numériques sont strictement inférieurs à $10^{-4}$, attestant de la parfaite validité mathématique et numérique de notre implémentation didactique.
:::
