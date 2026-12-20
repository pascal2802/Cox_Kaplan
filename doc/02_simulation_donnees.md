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

# 2. Simulation de Données Synthétiques Justifiées

::::{grid} 2
:gutter: 2
:class-container: mb-4

:::{grid-item-card} 📓 Jupyter Notebook
:text-align: center
{download}`Télécharger 02_simulation_donnees.ipynb <downloads/notebooks/02_simulation_donnees.ipynb>`
:::

:::{grid-item-card} 🐍 Script Python
:text-align: center
{download}`Télécharger 02_simulation_donnees.py <downloads/scripts/02_simulation_donnees.py>`
:::
::::

Pour enseigner et valider empiriquement des modèles statistiques, il est primordial de disposer de données où la **vérité terrain** (*ground truth*) est rigoureusement connue.

---

## Fondement Théorique : Méthode d'Inversion de Bender et al. (2005)

Sous le modèle à risques proportionnels de Cox :

$$
\lambda(t \mid X) = \lambda_0(t) \exp(X\beta)
$$

La fonction de hasard cumulé conditionnelle s'écrit :

$$
\Lambda(t \mid X) = \Lambda_0(t) \exp(X\beta)
$$

Par le théorème de la transformation intégrale de probabilité, si $T$ admet pour fonction de survie $S(t \mid X)$, alors $U = S(T \mid X) \sim \mathcal{U}(0, 1)$ :

$$
\exp\left(-\Lambda_0(T) \exp(X\beta)\right) = U \implies \Lambda_0(T) = -\frac{\log(U)}{\exp(X\beta)}
$$

En inversant la fonction de hasard cumulé de base $\Lambda_0$ :

$$
T = \Lambda_0^{-1}\left( -\frac{\log(U)}{\exp(X\beta)} \right)
$$

### Choix de la Loi de Base de Weibull
Pour une loi de Weibull de paramètre d'échelle $\lambda > 0$ et de forme $\rho > 0$ :
- $\lambda_0(t) = \lambda \rho t^{\rho - 1}$
- $\Lambda_0(t) = \lambda t^\rho \implies \Lambda_0^{-1}(y) = \left( \frac{y}{\lambda} \right)^{1/\rho}$

La formule exacte de simulation d'un temps d'événement théorique est donc :

$$
T = \left( -\frac{\log(U)}{\lambda \exp(X\beta)} \right)^{1/\rho}, \quad U \sim \mathcal{U}(0, 1)
$$

:::{tip}
Cette méthode garantit que **l'hypothèse des risques proportionnels est exactement respectée** et que le vrai Hazard Ratio d'une covariable $k$ vaut rigoureusement $\operatorname{HR}_k = \exp(\beta_k)$.
:::

---

## Scénario 1 : Essai Clinique en Oncologie

Dans cet essai clinique ($N=250$), nous comparons un **nouveau traitement** expérimental au traitement de référence :
- `treatment` (0 ou 1) : $\beta = \log(0.50) \approx -0.693$ $\implies$ **$\operatorname{HR} = 0.50$** (réduction de 50% du risque de récidive/décès).
- `age_centered` (âge centré à 60 ans par dizaine) : $\beta = \log(1.40) \approx 0.336$ $\implies$ **$\operatorname{HR} = 1.40$**.
- `tumor_stage` (stade 1, 2, 3) : $\beta = \log(1.60) \approx 0.470$ $\implies$ **$\operatorname{HR} = 1.60$**.
- **Censure** : Administrative à 36 mois + perdus de vue aléatoires.

Générons cet échantillon et affichons les premières lignes :

```{code-cell} python
from cox_km.data_generators import generate_clinical_trial_data

df_medical, meta_medical = generate_clinical_trial_data(n_samples=250, seed=42)

print(f"Description : {meta_medical.description}")
print(f"Taux de censure observé : {meta_medical.censoring_rate:.1%}")
print("Vrais Hazard Ratios théoriques :", meta_medical.true_hazard_ratios)
df_medical.head(8)
```

---

## Scénario 2 : Fiabilité Industrielle de Roulements Mécaniques

Dans cette étude de fiabilité ($N=300$), nous suivons la durée de vie (en heures de fonctionnement) de roulements de turbopompes :
- `stress_level` (charge mécanique) : $\beta = \log(1.80) \approx 0.588$ $\implies$ **$\operatorname{HR} = 1.80$** (facteur aggravant).
- `temp_centered` (température de fonctionnement) : $\beta = \log(1.50) \approx 0.405$ $\implies$ **$\operatorname{HR} = 1.50$** par tranche de 10°C.
- `synthetic_lubricant` (lubrifiant synthétique haute performance vs standard) : $\beta = \log(0.45) \approx -0.799$ $\implies$ **$\operatorname{HR} = 0.45$** (-55% de risque de défaillance).
- **Censure** : Fin de la campagne d'essai à 1000 heures ou maintenance préventive programmée.

```{code-cell} python
from cox_km.data_generators import generate_industrial_reliability_data

df_indus, meta_indus = generate_industrial_reliability_data(n_samples=300, seed=123)

print(f"Description : {meta_indus.description}")
print(f"Taux de censure observé : {meta_indus.censoring_rate:.1%}")
print("Vrais Hazard Ratios théoriques :", meta_indus.true_hazard_ratios)
df_indus.head(8)
```

---

## Distribution des Durées Observées et Événements

Visualisons la distribution des temps observés et la répartition des événements vs censures :

```{code-cell} python
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

# Médical
events_med = df_medical[df_medical["event"] == 1]["duration"]
censor_med = df_medical[df_medical["event"] == 0]["duration"]
ax1.hist([events_med, censor_med], bins=20, stacked=True, color=["#d62728", "#1f77b4"], label=["Événement (décès/récidive)", "Censuré (vivant/perdu)"])
ax1.set_xlabel("Durée de suivi (mois)")
ax1.set_ylabel("Nombre de patients")
ax1.set_title("Essai Médical (Oncologie)")
ax1.legend()
ax1.grid(True, linestyle="--", alpha=0.4)

# Industriel
events_ind = df_indus[df_indus["event"] == 1]["duration_hours"]
censor_ind = df_indus[df_indus["event"] == 0]["duration_hours"]
ax2.hist([events_ind, censor_ind], bins=20, stacked=True, color=["#ff7f0e", "#2ca02c"], label=["Panne / Défaillance", "Censuré (révision sans panne)"])
ax2.set_xlabel("Durée de fonctionnement (heures)")
ax2.set_ylabel("Nombre d'équipements")
ax2.set_title("Fiabilité Industrielle (Roulements)")
ax2.legend()
ax2.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
```
