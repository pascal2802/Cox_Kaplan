# Cox & Kaplan-Meier : Dépôt Pédagogique d'Analyse de Survie

Ce dépôt est une ressource pédagogique conçue pour décortiquer, comprendre et valider les mécanismes mathématiques et algorithmiques de l'analyse de survie (Time-to-Event Analysis) :
1. **L'estimateur de Kaplan-Meier** : décomposition de la table de vie, variance par la **formule de Greenwood**, intervalles de confiance linéaires et log-log, et **test du Log-Rank**.
2. **Le modèle à risques proportionnels de Cox** : dérivation de la log-vraisemblance partielle de Breslow, optimisation par **Newton-Raphson**, calcul des erreurs-types par inversion de la matrice d'information observée, calcul du **Hazard Ratio (HR)** et de son **intervalle de confiance à 95%**, et test de Wald.
3. **Génération synthétique justifiée** : simulation d'événements censurés par inversion de fonction de hasard cumulé sous loi de Weibull (scénario médical oncologique et scénario industriel de fiabilité de composants).
4. **Validation croisée** : comparaison systématique et automatisée entre notre implémentation "from-scratch" et la bibliothèque de référence `lifelines`.
5. **Documentation exécutable** : documentation technique intégrale en Markdown avec Sphinx et `myst-nb`.

---

## Installation et démarrage rapide avec `uv`

Ce projet utilise [uv](https://github.com/astral-sh/uv), gestionnaire de paquets et d'environnements Python ultra-rapide.

```bash
# Cloner le dépôt et se placer dedans
cd Cox_Kaplan

# Installer les dépendances et le package en mode éditable (avec dev et docs)
uv sync --all-extras

# Exécuter les tests unitaires et de validation croisée
uv run pytest

# Générer la documentation Sphinx en HTML
uv run sphinx-build -b html doc doc/_build/html
```

---

## Structure du projet

```text
.
├── pyproject.toml              # Configuration du package, dépendances uv et outils de dev
├── src/
│   └── cox_km/
│       ├── __init__.py
│       ├── data_generators.py   # Simulateur Weibull/Cox (scénarios médical et industriel)
│       ├── kaplan_meier.py      # Estimateur KM, Greenwood, IC, Log-Rank didactiques
│       ├── cox_ph.py            # Modèle de Cox, vraisemblance partielle, Newton-Raphson, HR & IC
│       └── plots.py             # Tracés graphiques (survie, IC, forest plots de Hazard Ratio)
├── tests/
│   ├── test_data_generators.py  # Tests des lois et des taux de censure
│   ├── test_kaplan_meier.py     # Validation numérique stricte vs lifelines.KaplanMeierFitter
│   └── test_cox_ph.py           # Validation numérique stricte vs lifelines.CoxPHFitter
└── doc/
    ├── conf.py                  # Configuration Sphinx (MyST-NB, Furo, MathJax)
    ├── index.md                 # Table des matières et introduction
    ├── 01_concepts_survie.md    # Censure, fonction de risque, fonction de survie
    ├── 02_simulation_donnees.md  # Justification mathématique et génération
    ├── 03_kaplan_meier.md       # Table de contingence, Greenwood, IC, Log-rank
    ├── 04_cox_hazard_ratio.md   # Dérivation log-vraisemblance, Hessienne, HR et IC
    └── 05_validation_croisee.md # Comparaison chiffrée from-scratch vs lifelines
```
