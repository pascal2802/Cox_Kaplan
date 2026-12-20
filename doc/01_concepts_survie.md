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

# 1. Fondements de l'Analyse de Survie

::::{grid} 2
:gutter: 2
:class-container: mb-4

:::{grid-item-card} 📓 Jupyter Notebook
:text-align: center
{download}`Télécharger 01_concepts_survie.ipynb <downloads/notebooks/01_concepts_survie.ipynb>`
:::

:::{grid-item-card} 🐍 Script Python
:text-align: center
{download}`Télécharger 01_concepts_survie.py <downloads/scripts/01_concepts_survie.py>`
:::
::::

L'**analyse de survie** (*Survival Analysis* ou *Time-to-Event Analysis*) s'intéresse au temps écoulé jusqu'à la survenue d'un événement d'intérêt :
- **En santé** : guérison, récidive tumorale, décès, sortie d'hôpital.
- **En ingénierie / industrie** : rupture mécanique, défaillance d'un composant électronique, arrêt imprévu d'une ligne de production.

---

## Pourquoi la régression classique échoue-t-elle ?

Considérons une étude clinique sur 3 ans :
1. Certains patients ont vécu l'événement au mois 14 : leur durée exacte $T=14$ est connue.
2. D'autres patients sont toujours vivants et sains à la fin de l'étude (mois 36) : on sait seulement que $T > 36$.
3. Un patient déménage au mois 18 et devient perdu de vue : on sait seulement que $T > 18$.

:::{important}
Si l'on éliminait les individus non défaillants ou si l'on traitait leur temps de censure comme un temps d'événement, on introduirait un **biais d'attrition majeur** sous-estimant drastiquement la survie réelle.
:::

---

## Formalisation Mathématique de la Censure à Droite

Pour chaque individu $i \in \{1, \dots, n\}$ :
- $T_i \ge 0$ : variable aléatoire du **temps réel de l'événement**.
- $C_i \ge 0$ : variable aléatoire du **temps de censure**.
- $Y_i = \min(T_i, C_i)$ : **temps de suivi observé**.
- $\delta_i = \mathbb{I}(T_i \le C_i) \in \{0, 1\}$ : **indicateur d'événement** (1 si événement observé, 0 si censuré).

### L'hypothèse de Censure Non Informative
Tous les modèles standards (Kaplan-Meier, Cox) supposent que $T$ et $C$ sont **conditionnellement indépendants** sachant les covariables $X$ : le fait d'être censuré à l'instant $t$ n'apporte pas d'information sur le risque futur de défaillance par rapport aux individus toujours suivis.

---

## Les Trois Fonctions Fondamentales

### 1. La Fonction de Survie $S(t)$

Elle représente la probabilité qu'un sujet survive au-delà du temps $t$ :

$$
S(t) = \mathbb{P}(T > t) = 1 - F(t) = \int_t^{+\infty} f(u) \, du
$$

Propriétés : $S(0) = 1$, $S(t)$ est décroissante, et $\lim_{t \to \infty} S(t) = 0$.

### 2. Le Taux de Risque Instantané $\lambda(t)$ (Hazard Function)

Il mesure le taux instantané de survenue de l'événement par unité de temps, conditionnellement au fait d'avoir survécu jusqu'à l'instant $t$ :

$$
\lambda(t) = \lim_{\Delta t \to 0} \frac{\mathbb{P}(t \le T < t + \Delta t \mid T \ge t)}{\Delta t} = \frac{f(t)}{S(t)} = -\frac{S'(t)}{S(t)} = -\frac{d}{dt} \log S(t)
$$

### 3. Le Risque Cumulé $\Lambda(t)$ (Cumulative Hazard)

Il s'obtient en intégrant le taux de hasard :

$$
\Lambda(t) = \int_0^t \lambda(u) \, du = -\log S(t) \iff S(t) = \exp(-\Lambda(t))
$$

---

## Illustration Graphique Interactive

Visualisons la relation entre $\lambda(t)$ et $S(t)$ pour différentes formes de risque (constant, croissant avec l'usure, décroissant) :

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt

t = np.linspace(0.01, 10, 300)

# Scénario 1 : Risque constant (Loi Exponentielle, rho=1) -> pas d'effet d'usure
lambda_exp = 0.2 * np.ones_like(t)
surv_exp = np.exp(-0.2 * t)

# Scénario 2 : Risque croissant (Weibull rho=1.8 > 1) -> usure, fatigue mécanique, vieillissement
lambda_weibull_up = 0.1 * 1.8 * (t ** (1.8 - 1))
surv_weibull_up = np.exp(-0.1 * (t ** 1.8))

# Scénario 3 : Risque décroissant (Weibull rho=0.6 < 1) -> mortalité infantile / rodage
lambda_weibull_down = 0.4 * 0.6 * (t ** (0.6 - 1))
surv_weibull_down = np.exp(-0.4 * (t ** 0.6))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

# Taux de risque
ax1.plot(t, lambda_exp, label="Constant (ρ=1, Exponentielle)", color="#1f77b4", lw=2)
ax1.plot(t, lambda_weibull_up, label="Croissant (ρ=1.8, Usure)", color="#d62728", lw=2)
ax1.plot(t, lambda_weibull_down, label="Décroissant (ρ=0.6, Rodage)", color="#2ca02c", lw=2)
ax1.set_xlabel("Temps t")
ax1.set_ylabel("Taux de hasard instantané λ(t)")
ax1.set_title("Taux de Risque Instantané λ(t)")
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend()

# Fonction de survie S(t)
ax2.plot(t, surv_exp, label="Constant (ρ=1)", color="#1f77b4", lw=2)
ax2.plot(t, surv_weibull_up, label="Croissant (ρ=1.8)", color="#d62728", lw=2)
ax2.plot(t, surv_weibull_down, label="Décroissant (ρ=0.6)", color="#2ca02c", lw=2)
ax2.set_xlabel("Temps t")
ax2.set_ylabel("Probabilité de survie S(t)")
ax2.set_title("Fonction de Survie Associée S(t) = exp(-Λ(t))")
ax2.grid(True, linestyle="--", alpha=0.5)
ax2.legend()

plt.tight_layout()
plt.show()
```
