# Plan d'Implémentation : Dépôt Pédagogique Cox & Kaplan-Meier

## 1. Contexte & Objectif
Ce dépôt a pour vocation d'expliquer en profondeur, avec clarté mathématique et rigueur statistique, les concepts et algorithmes de l'analyse de survie :
- L'estimateur non paramétrique de **Kaplan-Meier**, sa variance via la **formule de Greenwood**, ses intervalles de confiance (linéaire et transformation log-log) et le **test du Log-Rank** entre groupes.
- Le modèle semi-paramétrique à risques proportionnels de **Cox**, l'estimation par **vraisemblance partielle de Breslow**, l'optimisation par **Newton-Raphson**, la matrice d'information de Fisher observée, le calcul du **Hazard Ratio (HR)**, de son **intervalle de confiance à 95%** et du test de Wald.
- L'illustration sur des données synthétiques justifiées théoriquement (simulation par inversion de risque cumulé de Weibull) pour deux domaines : **oncologie médicale** et **fiabilité industrielle**.
- La validation croisée automatisée par rapport à `lifelines`.
- Une documentation moderne générée par Sphinx avec **MyST-NB** permettant d'exécuter directement les notebooks Markdown et d'insérer les visualisations et tables.

---

## 2. Feuille de route par sous-tâches

### Phase 1 : Environnement & Dépendances (`uv`)
- Configuration de `pyproject.toml` avec `uv`.
- Synchronisation des dépendances (`uv sync --all-extras`).
- Vérification de l'environnement virtuel et des versions des bibliothèques (`lifelines`, `sphinx`, `myst-nb`).

### Phase 2 : Générateur de Données Synthétiques (`src/cox_km/data_generators.py`)
- Justification théorique : Simulation selon Bender, Augustin & Blettner (2005) :
  $$T = \left( -\frac{\log(U)}{\lambda \exp(X\beta)} \right)^{1/\rho}$$
  pour une distribution de base de Weibull avec forme $\rho$ et échelle $\lambda$.
- Ajout d'une censure administrative à $T_{\text{max}}$ et d'une censure aléatoire exponentielle/uniforme pour reproduire les pertes de vue ou la maintenance préventive.
- Scénario 1 : **Médical** (Essai clinique comparatif avec traitement, âge, stade tumoral).
- Scénario 2 : **Industriel** (Fiabilité de turbopompes avec contraintes de température, vibration, lubrification).
- Tests unitaires dans `tests/test_data_generators.py`.

### Phase 3 : Estimateur de Kaplan-Meier & Greenwood (`src/cox_km/kaplan_meier.py`)
- Tri chronologique des temps uniques d'événements.
- Calcul pour chaque temps $t_i$ : population à risque $n_i$, événements $d_i$, censures $c_i$.
- Probabilité conditionnelle de survie $p_i = 1 - d_i/n_i$, fonction de survie $S(t) = \prod_{t_i \le t} p_i$.
- Variance asymptotique par la formule de Greenwood :
  $$\widehat{\operatorname{Var}}(S(t)) = S(t)^2 \sum_{t_i \le t} \frac{d_i}{n_i(n_i - d_i)}$$
- Calcul des intervalles de confiance à $(1-\alpha)\%$ :
  - Linéaire classique : $S(t) \pm z_{1-\alpha/2} \cdot \operatorname{SE}(S(t))$
  - Log-log (borné dans $[0, 1]$) : $S(t)^{\exp\left(\pm z_{1-\alpha/2} \frac{\operatorname{SE}(S(t))}{S(t) \ln S(t)}\right)}$
- Test du Log-Rank (Mantel-Haenszel) pour tester $H_0 : S_1(t) = S_2(t)$.
- Export en DataFrame pédagogique détaillé de la table de survie.
- Validation croisée stricte dans `tests/test_kaplan_meier.py` contre `lifelines.KaplanMeierFitter`.

### Phase 4 : Modèle de Cox & Hazard Ratio (`src/cox_km/cox_ph.py`)
- Formulation de la log-vraisemblance partielle de Breslow :
  $$\ell(\beta) = \sum_{i: d_i=1} \left( X_i \beta - \log \sum_{j \in R(t_i)} \exp(X_j \beta) \right)$$
- Calcul du vecteur score $U(\beta) = \frac{\partial \ell}{\partial \beta}$ (gradient).
- Calcul de la matrice d'information observée $I(\beta) = -\frac{\partial^2 \ell}{\partial \beta \partial \beta^T}$ (Hessienne).
- Algorithme d'optimisation de Newton-Raphson :
  $$\beta^{(m+1)} = \beta^{(m)} + I(\beta^{(m)})^{-1} U(\beta^{(m)})$$
- Inversion de la matrice d'information pour obtenir la matrice de variance-covariance $\widehat{\Sigma} = I(\hat{\beta})^{-1}$.
- Erreurs-types : $\operatorname{SE}(\hat{\beta}_k) = \sqrt{\widehat{\Sigma}_{kk}}$.
- Calcul du Hazard Ratio : $\operatorname{HR}_k = \exp(\hat{\beta}_k)$.
- Calcul de l'intervalle de confiance à 95% du Hazard Ratio :
  $$\operatorname{IC}_{95\%}(\operatorname{HR}_k) = \left[ \exp\left(\hat{\beta}_k - 1.96 \cdot \operatorname{SE}(\hat{\beta}_k)\right), \; \exp\left(\hat{\beta}_k + 1.96 \cdot \operatorname{SE}(\hat{\beta}_k)\right) \right]$$
- Statistique de Wald : $z = \hat{\beta}_k / \operatorname{SE}(\hat{\beta}_k)$, p-valeur bilatérale.
- Validation croisée stricte dans `tests/test_cox_ph.py` contre `lifelines.CoxPHFitter`.

### Phase 5 : Visualisation Pédagogique (`src/cox_km/plots.py`)
- Fonctions pour tracer les courbes de survie en escalier avec bandes de confiance.
- Tracé comparatif de plusieurs groupes avec table du nombre de sujets à risque sous l'axe des abscisses.
- Forest plot des Hazard Ratios avec leurs intervalles de confiance à 95%.

### Phase 6 : Documentation Sphinx MyST-NB (`doc/`)
- Configuration `doc/conf.py` (extensions: `myst_nb`, `sphinx_copybutton`, `sphinx_design`, thème `furo`).
- Rédaction en Markdown de tous les chapitres pédagogiques.
- Compilation HTML via `uv run sphinx-build -b html doc doc/_build/html` et vérification sans avertissements.

---

## 3. Critères d'Acceptation
1. `uv sync` installe l'ensemble des dépendances sans conflit.
2. La suite de tests `pytest` passe à 100% avec une couverture de code $> 90\%$.
3. La tolérance numérique entre nos calculs from-scratch et `lifelines` est respectée ($< 10^{-5}$ pour KM, $< 10^{-4}$ pour Cox).
4. La documentation Sphinx se compile proprement et affiche les tableaux, formules MathJax et graphiques générés dynamiquement par MyST-NB.
