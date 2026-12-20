"""Modèle de Cox à risques proportionnels (Cox Proportional Hazards) et Hazard Ratio.

Ce module implémente de manière didactique et pas à pas :
1. La log-vraisemblance partielle de Breslow pour les données censurées avec ex æquo.
2. Le vecteur score (gradient) et la matrice d'information observée (Hessienne).
3. L'algorithme d'optimisation itératif de Newton-Raphson.
4. L'inversion de la matrice d'information pour extraire les erreurs-types asymptotiques.
5. Le calcul des Hazard Ratios (HR = exp(β)) et de leurs intervalles de confiance à (1 - α)%.
6. Le test de Wald (statistique z et p-valeur) et le test du rapport de vraisemblance.
7. L'estimateur de Breslow de la fonction de hasard cumulé de base Λ₀(t) et de survie S₀(t).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


class CoxPHFitter:
    """Modèle à risques proportionnels de Cox ajusté par vraisemblance partielle de Breslow.

    Exemple didactique :
    --------------------
    >>> cph = CoxPHFitter()
    >>> cph.fit(df, duration_col="duration", event_col="event", formula=["treatment", "age"])
    >>> print(cph.summary)
    """

    def __init__(
        self,
        alpha: float = 0.05,
        max_iter: int = 50,
        tol: float = 1e-7,
        step_halving: bool = True,
    ) -> None:
        """Initialise le modèle de Cox.

        Args:
            alpha: Seuil de risque pour les intervalles de confiance (défaut: 0.05 pour 95%).
            max_iter: Nombre maximal d'itérations de Newton-Raphson.
            tol: Tolérance de convergence sur la norme infinie du pas ||Δβ||_∞.
            step_halving: Active la réduction de pas si la log-vraisemblance décroît.
        """
        if not (0 < alpha < 1):
            raise ValueError(f"alpha doit être dans ]0, 1[ (reçu : {alpha})")

        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.step_halving = step_halving

        # Attributs estimés
        self.params_: np.ndarray | None = None
        self.covariate_names_: list[str] | None = None
        self.standard_errors_: np.ndarray | None = None
        self.hazard_ratios_: np.ndarray | None = None
        self.confidence_intervals_: np.ndarray | None = None
        self.variance_matrix_: np.ndarray | None = None
        self.log_likelihood_: float | None = None
        self.log_likelihood_null_: float | None = None
        self.summary: pd.DataFrame | None = None
        self.baseline_hazard_: pd.DataFrame | None = None
        self.baseline_survival_: pd.DataFrame | None = None
        self.n_iterations_: int = 0
        self.converged_: bool = False

    def _partial_log_likelihood(
        self,
        beta: np.ndarray,
        x_mat: np.ndarray,
        risk_sets: list[np.ndarray],
        event_sets: list[np.ndarray],
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Calcule la log-vraisemblance partielle, le vecteur score et la matrice d'information.

        Approximation de Breslow :
        -------------------------
        À chaque temps d'événement distinct t_k :
        - d_k : nombre d'événements observés
        - s_k = ∑_{i ∈ D_k} X_i : somme des covariables des individus ayant subi l'événement
        - S_0(k) = ∑_{j ∈ R_k} exp(X_j β)
        - S_1(k) = ∑_{j ∈ R_k} exp(X_j β) X_j
        - S_2(k) = ∑_{j ∈ R_k} exp(X_j β) X_j X_j^T
        - X̄(k) = S_1(k) / S_0(k)
        - V(k) = S_2(k) / S_0(k) - X̄(k) X̄(k)^T

        Log-vraisemblance :
            ℓ(β) = ∑_k [ s_k β - d_k log(S_0(k)) ]
        Gradient (Score) :
            U(β) = ∑_k [ s_k - d_k X̄(k) ]
        Information observée (Hessienne négative) :
            I(β) = ∑_k [ d_k V(k) ]
        """
        p = len(beta)
        linear_predictor = x_mat @ beta

        # Stabilisation numérique pour éviter overflow dans exp()
        max_lp = np.max(linear_predictor)
        exp_lp = np.exp(linear_predictor - max_lp)

        log_lik = 0.0
        score = np.zeros(p, dtype=float)
        info_matrix = np.zeros((p, p), dtype=float)

        for r_idx, e_idx in zip(risk_sets, event_sets, strict=False):
            d_k = len(e_idx)
            if d_k == 0:
                continue

            # Somme des covariables des événements
            s_k = x_mat[e_idx].sum(axis=0)

            # Éléments de l'ensemble à risque
            theta_r = exp_lp[r_idx]
            x_r = x_mat[r_idx]

            s0 = np.sum(theta_r)
            s1 = np.sum(theta_r[:, None] * x_r, axis=0)
            # s2 = ∑ θ_j X_j X_j^T
            s2 = (x_r.T * theta_r) @ x_r

            x_bar = s1 / s0
            v_k = (s2 / s0) - np.outer(x_bar, x_bar)

            # Contribution à la log-vraisemblance
            # On réintègre max_lp : log(∑ exp(Xβ)) = max_lp + log(∑ exp(Xβ - max_lp))
            log_lik += float(s_k @ beta - d_k * (np.log(s0) + max_lp))

            # Contribution au score
            score += s_k - d_k * x_bar

            # Contribution à la matrice d'information
            info_matrix += d_k * v_k

        return log_lik, score, info_matrix

    def fit(
        self,
        df: pd.DataFrame,
        duration_col: str,
        event_col: str,
        formula: list[str] | None = None,
    ) -> CoxPHFitter:
        """Ajuste le modèle de Cox sur un DataFrame par descente de Newton-Raphson.

        Args:
            df: DataFrame contenant les covariables, durées et événements.
            duration_col: Nom de la colonne des durées observées Y_i >= 0.
            event_col: Nom de la colonne des événements binaires δ_i ∈ {0, 1}.
            formula: Liste des colonnes covariables à inclure. Si None, toutes les colonnes
                autres que duration_col et event_col sont utilisées.

        Returns:
            CoxPHFitter: L'instance ajustée.
        """
        if duration_col not in df.columns or event_col not in df.columns:
            raise KeyError(
                f"Les colonnes '{duration_col}' et '{event_col}' doivent être présentes."
            )

        if formula is None:
            covariate_names = [c for c in df.columns if c not in (duration_col, event_col)]
        else:
            covariate_names = list(formula)

        if len(covariate_names) == 0:
            raise ValueError("Au moins une covariable doit être fournie dans le modèle de Cox.")

        durations = df[duration_col].to_numpy(dtype=float)
        events = df[event_col].to_numpy(dtype=int)
        x_mat = df[covariate_names].to_numpy(dtype=float)

        if np.any(durations < 0):
            raise ValueError("Toutes les durées doivent être positives ou nulles.")
        if not set(np.unique(events)).issubset({0, 1}):
            raise ValueError("Les événements doivent être 0 (censuré) ou 1 (événement).")

        n_samples, p = x_mat.shape
        self.covariate_names_ = covariate_names

        # Pré-calcul des ensembles d'événements et des ensembles à risque (risk sets)
        # On identifie tous les temps uniques où au moins un événement est survenu
        event_mask = events == 1
        unique_event_times = np.sort(np.unique(durations[event_mask]))

        if len(unique_event_times) == 0:
            raise ValueError("Aucun événement observé dans les données.")

        risk_sets: list[np.ndarray] = []
        event_sets: list[np.ndarray] = []
        d_k_list: list[int] = []

        for t in unique_event_times:
            # À risque au temps t : duration >= t
            r_idx = np.where(durations >= t)[0]
            # Événements au temps t : duration == t et event == 1
            e_idx = np.where((durations == t) & event_mask)[0]

            risk_sets.append(r_idx)
            event_sets.append(e_idx)
            d_k_list.append(len(e_idx))

        # 1. Calcul de la log-vraisemblance nulle (β = 0)
        beta_current = np.zeros(p, dtype=float)
        log_lik_null, _, _ = self._partial_log_likelihood(
            beta_current, x_mat, risk_sets, event_sets
        )
        self.log_likelihood_null_ = float(log_lik_null)

        # 2. Algorithme de Newton-Raphson : β^(m+1) = β^(m) + I(β^(m))^(-1) U(β^(m))
        converged = False
        log_lik_current = log_lik_null

        for iteration in range(1, self.max_iter + 1):
            log_lik, score, info = self._partial_log_likelihood(
                beta_current, x_mat, risk_sets, event_sets
            )

            # Inversion de la matrice d'information pour obtenir la direction de Newton
            try:
                delta_beta = np.linalg.solve(info, score)
            except np.linalg.LinAlgError:
                # Régularisation minime uniquement en cas de quasi-colinéarité
                diag_reg = 1e-9 * np.eye(p)
                delta_beta = np.linalg.solve(info + diag_reg, score)

            # Vérification de convergence
            if np.max(np.abs(delta_beta)) < self.tol:
                converged = True
                self.n_iterations_ = iteration
                beta_current = beta_current + delta_beta
                log_lik_current, _, info = self._partial_log_likelihood(
                    beta_current, x_mat, risk_sets, event_sets
                )
                break

            # Step halving (backtracking) si nécessaire
            step = 1.0
            if self.step_halving:
                candidate_beta = beta_current + step * delta_beta
                candidate_ll, _, _ = self._partial_log_likelihood(
                    candidate_beta, x_mat, risk_sets, event_sets
                )
                halving_iter = 0
                while candidate_ll < log_lik and halving_iter < 10:
                    step *= 0.5
                    candidate_beta = beta_current + step * delta_beta
                    candidate_ll, _, _ = self._partial_log_likelihood(
                        candidate_beta, x_mat, risk_sets, event_sets
                    )
                    halving_iter += 1
                beta_current = candidate_beta
                log_lik_current = candidate_ll
            else:
                beta_current = beta_current + delta_beta
                log_lik_current = log_lik

            self.n_iterations_ = iteration

        self.converged_ = converged
        self.params_ = beta_current
        self.log_likelihood_ = float(log_lik_current)

        # 3. Matrice de variance-covariance asymptotique Σ = I(β̂)^(-1)
        _, _, final_info = self._partial_log_likelihood(self.params_, x_mat, risk_sets, event_sets)
        try:
            self.variance_matrix_ = np.linalg.inv(final_info)
        except np.linalg.LinAlgError:
            self.variance_matrix_ = np.linalg.pinv(final_info)

        self.standard_errors_ = np.sqrt(np.maximum(0.0, np.diag(self.variance_matrix_)))

        # 4. Hazard Ratio HR = exp(β) et intervalles de confiance à (1 - α)%
        self.hazard_ratios_ = np.exp(self.params_)
        z_crit = stats.norm.ppf(1.0 - self.alpha / 2.0)

        # IC sur β : [β - z*se, β + z*se]
        coef_lower = self.params_ - z_crit * self.standard_errors_
        coef_upper = self.params_ + z_crit * self.standard_errors_

        # IC sur HR = exp(β) : [exp(β - z*se), exp(β + z*se)]
        hr_lower = np.exp(coef_lower)
        hr_upper = np.exp(coef_upper)
        self.confidence_intervals_ = np.column_stack([hr_lower, hr_upper])

        # 5. Test de Wald : z = β / se(β)
        z_scores = np.where(self.standard_errors_ > 0, self.params_ / self.standard_errors_, 0.0)
        p_values = 2.0 * stats.norm.sf(np.abs(z_scores))

        conf_level_pct = int(round((1.0 - self.alpha) * 100))

        # 6. Tableau récapitulatif pédagogique (summary)
        self.summary = pd.DataFrame(
            {
                "coef": self.params_,
                "exp(coef)": self.hazard_ratios_,
                "se(coef)": self.standard_errors_,
                f"coef lower {conf_level_pct}%": coef_lower,
                f"coef upper {conf_level_pct}%": coef_upper,
                f"exp(coef) lower {conf_level_pct}%": hr_lower,
                f"exp(coef) upper {conf_level_pct}%": hr_upper,
                "z": z_scores,
                "p": p_values,
                "-log2(p)": -np.log2(np.clip(p_values, 1e-300, 1.0)),
            },
            index=self.covariate_names_,
        )

        # 7. Estimateur de Breslow pour le risque cumulé de base Λ₀(t) et survie S₀(t)
        # dΛ₀(t_k) = d_k / ∑_{j ∈ R_k} exp(X_j β̂)
        exp_xb = np.exp(x_mat @ self.params_)
        delta_lambda0 = np.zeros(len(unique_event_times), dtype=float)

        for idx, (r_idx, d_k) in enumerate(zip(risk_sets, d_k_list, strict=False)):
            denom = np.sum(exp_xb[r_idx])
            if denom > 0:
                delta_lambda0[idx] = d_k / denom

        cum_hazard_baseline = np.cumsum(delta_lambda0)
        survival_baseline = np.exp(-cum_hazard_baseline)

        self.baseline_hazard_ = pd.DataFrame(
            {"cumulative_hazard": cum_hazard_baseline},
            index=unique_event_times,
        )
        self.baseline_survival_ = pd.DataFrame(
            {"baseline_survival": survival_baseline},
            index=unique_event_times,
        )

        return self

    def predict_partial_hazard(self, df: pd.DataFrame) -> np.ndarray:
        """Calcule le risque relatif exp(Xβ) pour de nouveaux individus.

        Args:
            df: DataFrame contenant les colonnes de covariables.

        Returns:
            np.ndarray: Risque partiel exp(Xβ) pour chaque ligne.
        """
        if self.params_ is None or self.covariate_names_ is None:
            raise RuntimeError("Le modèle doit être ajusté avec fit() avant d'appeler predict.")

        x_new = df[self.covariate_names_].to_numpy(dtype=float)
        return np.exp(x_new @ self.params_)

    def predict_survival_function(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prédit la courbe de survie S(t | X) = S₀(t)^exp(Xβ) pour de nouveaux individus.

        Args:
            df: DataFrame contenant les covariables des individus à prédire.

        Returns:
            pd.DataFrame: Table des probabilités de survie (index = temps, colonnes = individus).
        """
        if self.baseline_survival_ is None:
            raise RuntimeError("Le modèle doit être ajusté avec fit().")

        partial_hazards = self.predict_partial_hazard(df)
        base_surv = self.baseline_survival_["baseline_survival"].to_numpy()
        times = self.baseline_survival_.index.to_numpy()

        # S(t | X_i) = S₀(t) ^ exp(X_i β)
        # Shape : (n_times, n_individuals)
        surv_matrix = np.zeros((len(times), len(partial_hazards)), dtype=float)
        for i, ph in enumerate(partial_hazards):
            surv_matrix[:, i] = base_surv**ph

        cols = [f"subject_{j}" for j in range(len(partial_hazards))]
        return pd.DataFrame(surv_matrix, index=times, columns=cols)
