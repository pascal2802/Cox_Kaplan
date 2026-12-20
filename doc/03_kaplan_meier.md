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

# 3. L'Estimateur de Kaplan-Meier & Formule de Greenwood

::::{grid} 2
:gutter: 2
:class-container: mb-4

:::{grid-item-card} 📓 Jupyter Notebook
:text-align: center
{download}`Télécharger 03_kaplan_meier.ipynb <downloads/notebooks/03_kaplan_meier.ipynb>`
:::

:::{grid-item-card} 🐍 Script Python
:text-align: center
{download}`Télécharger 03_kaplan_meier.py <downloads/scripts/03_kaplan_meier.py>`
:::
::::

L'estimateur de **Kaplan-Meier** (1958), ou estimateur du produit limite (*product-limit estimator*), est la méthode non paramétrique de référence pour estimer la fonction de survie $S(t)$ en présence de censure à droite.

---

## Construction Mathématique Pas à Pas

Soient $t_1 < t_2 < \dots < t_K$ les temps distincts ordonnés où au moins un événement a été observé.

À chaque instant $t_i$ :
- $n_i$ : nombre de sujets **à risque** immédiatement avant $t_i$ ($Y_j \ge t_i$).
- $d_i$ : nombre d'**événements** survenus exactement au temps $t_i$.
- $c_i$ : nombre de sujets **censurés** dans l'intervalle $[t_i, t_{i+1})$.

La probabilité conditionnelle de survivre à l'instant $t_i$, sachant qu'on a survécu jusqu'à cet instant, s'estime par :

$$
p_i = 1 - \frac{d_i}{n_i} = \frac{n_i - d_i}{n_i}
$$

Par la règle de multiplication des probabilités conditionnelles :

$$
\hat{S}(t) = \prod_{t_i \le t} \left( 1 - \frac{d_i}{n_i} \right)
$$

---

## Dérivation de la Formule de Greenwood pour la Variance

Comment estimer l'incertitude sur $\hat{S}(t)$ ?
Passons au logarithme :

$$
\log \hat{S}(t) = \sum_{t_i \le t} \log \left( 1 - \frac{d_i}{n_i} \right)
$$

À chaque étape, $d_i$ peut être approximé par une loi binomiale $\mathcal{B}(n_i, q_i)$ où $q_i = \frac{d_i}{n_i}$.
La variance de $1 - \frac{d_i}{n_i}$ est :

$$
\operatorname{Var}\left(1 - \frac{d_i}{n_i}\right) = \frac{q_i (1 - q_i)}{n_i} = \frac{d_i (n_i - d_i)}{n_i^3}
$$

Par la **méthode delta** de premier ordre sur $g(u) = \log(u)$ avec $g'(u) = \frac{1}{u}$ :

$$
\operatorname{Var}\left(\log\left(1 - \frac{d_i}{n_i}\right)\right) \approx \left(\frac{1}{1 - d_i/n_i}\right)^2 \frac{d_i (n_i - d_i)}{n_i^3} = \frac{n_i^2}{(n_i - d_i)^2} \frac{d_i (n_i - d_i)}{n_i^3} = \frac{d_i}{n_i (n_i - d_i)}
$$

Comme les événements aux différents temps $t_i$ sont asymptotiquement indépendants :

$$
\operatorname{Var}(\log \hat{S}(t)) \approx \sum_{t_i \le t} \frac{d_i}{n_i (n_i - d_i)}
$$

En réappliquant la méthode delta sur $h(w) = \exp(w)$ avec $h'(w) = \exp(w) = S(t)$ :

$$
\widehat{\operatorname{Var}}(\hat{S}(t)) = \hat{S}(t)^2 \sum_{t_i \le t} \frac{d_i}{n_i (n_i - d_i)}
$$

C'est la célèbre **formule de Greenwood** (1926).
L'erreur-type asymptotique vaut :

$$
\operatorname{SE}(\hat{S}(t)) = \sqrt{\widehat{\operatorname{Var}}(\hat{S}(t))}
$$

---

## Intervalles de Confiance : Linéaire vs Log-Log

1. **Intervalle Linéaire Classique** :

   $$
   \hat{S}(t) \pm z_{1-\alpha/2} \cdot \operatorname{SE}(\hat{S}(t))
   $$

   *Défaut* : Lorsque $\hat{S}(t)$ est proche de 1 ou de 0, les bornes peuvent dépasser $[0, 1]$.

2. **Transformation Log-Log (Kalbfleisch & Prentice 1980)** :
   On pose $W(t) = \log(-\log \hat{S}(t))$. Par méthode delta, on construit l'IC sur $W(t)$ puis on inverse. Les bornes sont :

   $$
   \left[ \hat{S}(t)^{\exp\left(+z_{1-\alpha/2} \sigma(t)\right)}, \; \hat{S}(t)^{\exp\left(-z_{1-\alpha/2} \sigma(t)\right)} \right], \quad \text{avec } \sigma(t) = \frac{\operatorname{SE}(\hat{S}(t))}{\hat{S}(t) |\log \hat{S}(t)|}
   $$

   *Avantage* : **Strictement borné dans $]0, 1[$**, c'est la méthode par défaut de notre package et de `lifelines`.

---

## Démonstration : Table de Survie Didactique

Exécutons notre `KaplanMeierEstimator` sur la cohorte clinique pour observer toutes les étapes de calcul intermédiaires :

```{code-cell} python
from cox_km.data_generators import generate_clinical_trial_data
from cox_km.kaplan_meier import KaplanMeierEstimator

df, _ = generate_clinical_trial_data(n_samples=200, seed=42)

# Ajustement de notre estimateur from-scratch
km = KaplanMeierEstimator(alpha=0.05, conf_type="log-log")
km.fit(df["duration"], df["event"])

# Affichage des 10 premières lignes de la table de contingence détaillée
colonnes_cles = [
    "time", "n_at_risk", "events", "censored",
    "p_conditionnelle", "survival", "se", "ci_lower", "ci_upper"
]
km.survival_table_[colonnes_cles].head(10)
```

---

## Tracé Graphique avec Bandes de Confiance et Censures

```{code-cell} python
import matplotlib.pyplot as plt
from cox_km.plots import plot_kaplan_meier

fig, ax = plt.subplots(figsize=(8.5, 5))
plot_kaplan_meier(
    km,
    ax=ax,
    ci_show=True,
    show_censors=True,
    color="#2b5c8f",
    label="Cohorte Globale",
    title="Survie Globale de Kaplan-Meier avec Bandes de Greenwood (IC 95%)"
)
plt.show()
```

---

## Test du Log-Rank (Comparaison de Deux Groupes)

Le **test du Log-Rank** (Mantel-Cox) teste l'hypothèse nulle :

$$
H_0 : S_A(t) = S_B(t) \quad \forall t
$$

À chaque temps d'événement où $d_i = d_{1i} + d_{2i} > 0$ :

- Nombre d'événements attendus dans le groupe 1 sous $H_0$ :

  $$
  E_{1i} = n_{1i} \frac{d_i}{n_i}
  $$

- Variance sous loi hypergéométrique :

  $$
  V_{1i} = \frac{n_{1i} n_{2i} d_i (n_i - d_i)}{n_i^2 (n_i - 1)}
  $$

La statistique de test globale est :

$$
\chi^2 = \frac{\left( \sum (d_{1i} - E_{1i}) \right)^2}{\sum V_{1i}} \sim \chi^2(1)
$$

Appliquons le test pour comparer le groupe sous traitement et le groupe placebo :

```{code-cell} python
from cox_km.kaplan_meier import log_rank_test
from cox_km.plots import plot_survival_comparison

df_placebo = df[df["treatment"] == 0]
df_traitement = df[df["treatment"] == 1]

km_placebo = KaplanMeierEstimator().fit(df_placebo["duration"], df_placebo["event"])
km_traitement = KaplanMeierEstimator().fit(df_traitement["duration"], df_traitement["event"])

res_logrank = log_rank_test(
    durations_A=df_placebo["duration"],
    events_A=df_placebo["event"],
    durations_B=df_traitement["duration"],
    events_B=df_traitement["event"],
)

print(f"Événements observés Placebo : {res_logrank.observed_A:.0f} (attendus : {res_logrank.expected_A:.1f})")
print(f"Événements observés Traité  : {res_logrank.observed_B:.0f} (attendus : {res_logrank.expected_B:.1f})")
print(f"Statistique χ² : {res_logrank.test_statistic:.2f}, p-valeur : {res_logrank.p_value:.4e}")

fig, ax = plt.subplots(figsize=(9, 5.5))
plot_survival_comparison(
    estimators={"Standard / Placebo": km_placebo, "Nouveau Traitement": km_traitement},
    logrank_result=res_logrank,
    ax=ax,
    title="Comparaison de Survie : Traitement vs Placebo (Log-Rank)"
)
plt.show()
```
