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

# 4. Modèle de Cox, Vraisemblance Partielle & Hazard Ratio

::::{grid} 2
:gutter: 2
:class-container: mb-4

:::{grid-item-card} 📓 Jupyter Notebook
:text-align: center
{download}`Télécharger 04_cox_hazard_ratio.ipynb <downloads/notebooks/04_cox_hazard_ratio.ipynb>`
:::

:::{grid-item-card} 🐍 Script Python
:text-align: center
{download}`Télécharger 04_cox_hazard_ratio.py <downloads/scripts/04_cox_hazard_ratio.py>`
:::
::::

Tandis que Kaplan-Meier permet de comparer des groupes discrets de façon univariée, le **modèle à risques proportionnels de Cox** (1972) est un modèle de régression semi-paramétrique multivarié permettant d'estimer l'effet simultané de plusieurs covariables continues et catégorielles.

---

## Formulation Mathématique du Modèle

Le taux de risque instantané d'un sujet muni du vecteur de covariables $X = (X_1, \dots, X_p)$ est :

$$
\lambda(t \mid X) = \lambda_0(t) \exp\left(\sum_{j=1}^p X_j \beta_j\right) = \lambda_0(t) \exp(X\beta)
$$

où :
- $\lambda_0(t)$ est le **risque de base non paramétrique** (*baseline hazard*), commun à tous les sujets lorsque $X = 0$.
- $\exp(X\beta)$ est le **terme de risque relatif paramétrique**, constant dans le temps.

### L'Hypothèse des Risques Proportionnels (PH Assumption)
Pour deux individus $A$ et $B$ caractérisés par $X_A$ et $X_B$ :

$$
\frac{\lambda(t \mid X_A)}{\lambda(t \mid X_B)} = \frac{\lambda_0(t) \exp(X_A \beta)}{\lambda_0(t) \exp(X_B \beta)} = \exp\left( (X_A - X_B)\beta \right)
$$

Le ratio des risques instantanés est **indépendant du temps $t$** : c'est le **Hazard Ratio (HR)**.

:::{note} Interprétation du Hazard Ratio (HR)
- **$\operatorname{HR} = 1.0$** : La covariable n'a aucun effet sur la vitesse de survenue de l'événement.
- **$\operatorname{HR} < 1.0$** : Effet **protecteur**. Par exemple, $\operatorname{HR} = 0.60$ signifie une réduction de $40\%$ du taux instantané de défaillance.
- **$\operatorname{HR} > 1.0$** : Facteur de **risque**. Par exemple, $\operatorname{HR} = 1.50$ signifie une augmentation de $50\%$ du risque instantané.
:::

---

## La Log-Vraisemblance Partielle de Breslow

Le tour de force de David Cox consiste à éliminer le paramètre fonctionnel infini-dimensionnel $\lambda_0(t)$ sans le modéliser, en considérant la probabilité conditionnelle qu'un sujet donné subisse l'événement parmi l'ensemble des sujets encore à risque.

Pour des temps d'événements distincts ordonnés $t_1 < \dots < t_K$ avec ex æquo gérés par l'approximation de Breslow :

$$
L(\beta) = \prod_{k=1}^K \frac{\exp(s_k \beta)}{\left( \sum_{j \in R_k} \exp(X_j \beta) \right)^{d_k}}
$$

où $R_k = \{j : Y_j \ge t_k\}$ est l'ensemble à risque, et $s_k = \sum_{i \in D_k} X_i$ est la somme des covariables des $d_k$ défaillances observées à $t_k$.

En passant au logarithme :

$$
\ell(\beta) = \sum_{k=1}^K \left[ s_k \beta - d_k \log \left( \sum_{j \in R_k} \exp(X_j \beta) \right) \right]
$$

---

## Optimisation Numérique par Newton-Raphson

Pour trouver l'estimateur du maximum de vraisemblance partielle $\hat{\beta} = \arg\max \ell(\beta)$, nous calculons analytiquement :

1. **Le vecteur score (gradient)** :

   $$
   U(\beta) = \nabla \ell(\beta) = \sum_{k=1}^K \left( s_k - d_k \bar{X}(k, \beta) \right), \quad \text{avec } \bar{X}(k, \beta) = \frac{\sum_{j \in R_k} \exp(X_j \beta) X_j}{\sum_{j \in R_k} \exp(X_j \beta)}
   $$

2. **La matrice d'information observée (Hessienne négative)** :

   $$
   I(\beta) = -\nabla^2 \ell(\beta) = \sum_{k=1}^K d_k V(k, \beta)
   $$

   où $V(k, \beta)$ est la matrice de covariance pondérée des covariables dans l'ensemble à risque $R_k$.

3. **Itération de Newton-Raphson** :

   $$
   \beta^{(m+1)} = \beta^{(m)} + I(\beta^{(m)})^{-1} U(\beta^{(m)})
   $$

   L'algorithme converge quadratiquement en quelques itérations.

---

## Inférence Statistique : Intervalles de Confiance & Test de Wald

- **Matrice de variance-covariance asymptotique** :

  $$
  \widehat{\Sigma} = I(\hat{\beta})^{-1}
  $$

- **Erreurs-types** :

  $$
  \operatorname{SE}(\hat{\beta}_j) = \sqrt{\widehat{\Sigma}_{jj}}
  $$

- **Hazard Ratio et son Intervalle de Confiance à 95%** :

  $$
  \operatorname{HR}_j = \exp(\hat{\beta}_j)
  $$

  $$
  \operatorname{IC}_{95\%}(\operatorname{HR}_j) = \left[ \exp\left(\hat{\beta}_j - 1.96 \cdot \operatorname{SE}(\hat{\beta}_j)\right), \; \exp\left(\hat{\beta}_j + 1.96 \cdot \operatorname{SE}(\hat{\beta}_j)\right) \right]
  $$

- **Test de Wald** :

  $$
  z_j = \frac{\hat{\beta}_j}{\operatorname{SE}(\hat{\beta}_j)} \sim \mathcal{N}(0, 1) \text{ sous } H_0: \beta_j = 0
  $$

---

## Application 1 : Modèle de Cox sur l'Essai Médical

Ajustons notre modèle `CoxPHFitter` sur la cohorte d'oncologie :

```{code-cell} python
from cox_km.cox_ph import CoxPHFitter
from cox_km.data_generators import generate_clinical_trial_data
from cox_km.plots import plot_hazard_ratios_forest
import matplotlib.pyplot as plt

df_med, meta_med = generate_clinical_trial_data(n_samples=250, seed=42)

cph_med = CoxPHFitter(alpha=0.05)
cph_med.fit(
    df=df_med,
    duration_col="duration",
    event_col="event",
    formula=["treatment", "age_centered", "tumor_stage"]
)

# Affichage du tableau de synthèse complet
cph_med.summary
```

### Visualisation par Forest Plot

```{code-cell} python
fig, ax = plt.subplots(figsize=(8.5, 3.8))
plot_hazard_ratios_forest(
    cph_med,
    ax=ax,
    title="Impact des Covariables sur la Survie Globale (Essai Oncologique)"
)
plt.show()
```

---

## Application 2 : Modèle de Cox sur la Fiabilité Industrielle

Ajustons le modèle sur la durée de vie des turbopompes sous contraintes opérationnelles :

```{code-cell} python
from cox_km.data_generators import generate_industrial_reliability_data

df_ind, meta_ind = generate_industrial_reliability_data(n_samples=300, seed=123)

cph_ind = CoxPHFitter(alpha=0.05)
cph_ind.fit(
    df=df_ind,
    duration_col="duration_hours",
    event_col="event",
    formula=["stress_level", "temp_centered", "synthetic_lubricant"]
)

cph_ind.summary
```

### Forest Plot Industriel

```{code-cell} python
fig, ax = plt.subplots(figsize=(8.5, 3.8))
plot_hazard_ratios_forest(
    cph_ind,
    ax=ax,
    title="Facteurs de Défaillance de Roulements Industriels"
)
plt.show()
```

---

## Prédiction de Courbes de Survie Individuelles (Estimateur de Breslow)

Grâce à l'estimateur de Breslow, nous pouvons reconstruire la fonction de survie de base $\hat{S}_0(t)$ et prédire la survie attendue pour des profils industriels contrastés :
- Profil 1 : Stress élevé (+1.5 écart-type), forte température (85°C), lubrifiant minéral conventionnel.
- Profil 2 : Stress modéré (-0.5 écart-type), température normale (65°C), lubrifiant synthétique haute performance.

```{code-cell} python
import pandas as pd

profils = pd.DataFrame(
    {
        "stress_level": [1.5, -0.5],
        "temp_centered": [1.5, -0.5],       # (85-70)/10 = +1.5, (65-70)/10 = -0.5
        "synthetic_lubricant": [0, 1],     # 0: standard, 1: synthétique
    }
)

predictions = cph_ind.predict_survival_function(profils)

fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(predictions.index, predictions["subject_0"], label="Profil Sévère (Stress élevé, 85°C, Minéral)", color="#d62728", lw=2.2)
ax.plot(predictions.index, predictions["subject_1"], label="Profil Optimal (Stress faible, 65°C, Synthétique)", color="#2ca02c", lw=2.2)
ax.set_xlabel("Heures de fonctionnement")
ax.set_ylabel("Probabilité de non-défaillance S(t | X)")
ax.set_title("Prédiction de Fiabilité Personnalisée par le Modèle de Cox")
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend()
plt.show()
```
