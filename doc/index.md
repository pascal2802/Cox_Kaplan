# Guide Pédagogique : Analyse de Survie, Kaplan-Meier & Modèle de Cox

Bienvenue dans ce dépôt d'exemples didactiques consacré à **l'Analyse de Survie** (*Time-to-Event Analysis*).

Ce guide a été conçu pour détailler **pas à pas les mécanismes mathématiques et algorithmiques** :
- Comment se construit la table de contingence de **Kaplan-Meier** ?
- Comment la **formule de Greenwood** estime-t-elle la variance asymptotique ?
- Pourquoi les **intervalles de confiance log-log** évitent-ils les débordements hors de $[0, 1]$ ?
- Comment dérive-t-on la **log-vraisemblance partielle de Breslow** du modèle de Cox ?
- Comment l'optimisation par **Newton-Raphson** calcule-t-elle le **Hazard Ratio (HR)** et son **intervalle de confiance à 95%** ?
- Comment **générer des données synthétiques rigoureusement justifiées** respectant l'hypothèse des risques proportionnels (application clinique et fiabilité industrielle) ?

---

```{toctree}
:maxdepth: 2
:caption: Table des Matières

01_concepts_survie
02_simulation_donnees
03_kaplan_meier
04_cox_hazard_ratio
05_validation_croisee
06_api_reference
```

---

## Deux Scénarios Applicatifs Réalistes

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} 🏥 Domaine Médical (Oncologie)
Étude d'un essai clinique comparant un **nouveau traitement** anticancéreux au **standard de soins** chez $N=250$ patients.
- **Événement** : Récidive ou décès du patient.
- **Censure** : Fin de l'étude (censure administrative à 36 mois) ou perdus de vue.
- **Objectif** : Mesurer la réduction du risque relatif ($\text{HR} < 1$) apportée par la thérapie.
:::

:::{grid-item-card} ⚙️ Domaine Industriel (Fiabilité)
Suivi en banc d'essai de la durée de vie de roulements de **turbopompes** soumises à de fortes contraintes ($N=300$).
- **Événement** : Défaillance mécanique par fatigue / grippage.
- **Censure** : Arrêt de la campagne d'essai à 1000 heures ou maintenance préventive programmée.
- **Objectif** : Quantifier l'impact du lubrifiant synthétique ($\text{HR} \approx 0.45$) et de la température.
:::
::::

---

## Installation et Utilisation Rapide avec `uv`

Ce projet est orchestré par **`uv`**, garantissant des environnements reproductibles et ultra-rapides :

```bash
# Installation de l'environnement virtuel et des dépendances
uv sync --all-extras

# Lancement des tests unitaires et de validation croisée
uv run pytest

# Recompilation de cette documentation HTML
uv run sphinx-build -b html doc doc/_build/html
```
