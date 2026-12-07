"""Contrôleurs d'allocation des opérateurs de mutation.

Interface commune (un seul appel update par génération) :
    probs()  -> vecteur de probabilités de sélection des K opérateurs
    update(mean_rewards, counts, redundancy)
        mean_rewards : récompense moyenne par opérateur (NaN si l'opérateur n'a pas été utilisé)
        counts       : nombre d'applications par opérateur
        redundancy   : taux de descendants redondants par opérateur (NaN si non utilisé)

Le « jeu » est entièrement contenu dans ReplicatorMutator : les stratégies sont les opérateurs,
les proportions x_i = p_i évoluent selon les gains U_i par une dynamique de réplicateur discrète
(exponentielle), avec mutation (plancher eps/K) et pénalité de congestion optionnelle.
"""
import numpy as np


def normalise_rewards(m):
    """Divise par le maximum des |valeurs| (les NaN sont conservés).

    Les récompenses brutes se rétrécissent en fin de recherche ; cette normalisation garde les
    écarts RELATIFS entre opérateurs, donc le contrôleur continue de discriminer.
    """
    out = np.array(m, dtype=float)
    scale = np.nanmax(np.abs(out)) if np.any(~np.isnan(out)) else 0.0
    if not np.isfinite(scale) or scale < 1e-12:
        return np.where(np.isnan(out), np.nan, 0.0)
    return out / scale


class Controller:
    name = "controller"
    needs_redundancy = False      # True -> le GA calcule la redondance (coûteuse) et la fournit à update

    def __init__(self, K):
        self.K = K
        self.p = np.full(K, 1.0 / K)

    def probs(self):
        return self.p

    def update(self, mean_rewards, counts, redundancy):
        pass


class UniformMix(Controller):
    """Référence : les K opérateurs avec probabilité 1/K, sans adaptation."""
    name = "uniforme"


class FixedOperator(Controller):
    """Référence : un seul opérateur de mutation, toujours le même."""

    def __init__(self, K, index, label=None):
        super().__init__(K)
        self.p = np.zeros(K)
        self.p[index] = 1.0
        self.name = f"fixe-{label if label is not None else index}"


class AdaptivePursuit(Controller):
    """Référence AOS (Thierens, 2005) : l'opérateur au meilleur score est « poursuivi »."""

    def __init__(self, K, alpha=0.3, beta=0.2, eps=0.1):
        super().__init__(K)
        self.alpha, self.beta = alpha, beta
        self.p_min = eps / K
        self.p_max = 1.0 - (K - 1) * self.p_min
        self.q = np.zeros(K)
        self.name = "pursuit"

    def update(self, mean_rewards, counts, redundancy):
        u = normalise_rewards(mean_rewards)
        used = ~np.isnan(u)
        self.q[used] = (1 - self.alpha) * self.q[used] + self.alpha * u[used]
        best = int(np.argmax(self.q))
        target = np.full(self.K, self.p_min)
        target[best] = self.p_max
        self.p = self.p + self.beta * (target - self.p)
        self.p /= self.p.sum()


class ReplicatorMutator(Controller):
    """Jeu évolutionnaire entre opérateurs : réplicateur exponentiel + mutation (+ congestion).

    Gain de l'opérateur i :     U_i = q_i - mu * H_i
        q_i : récompense normalisée, lissée (moyenne mobile exponentielle, coefficient `smooth`)
        H_i : pénalité de congestion
              'none'       -> 0
              'share'      -> p_i^2                (surutilisation, comptage)
              'redundancy' -> p_i * rho_i           (surutilisation x redondance mesurée) ;
                              rho_i = part des descendants de l'opérateur i qui tombent dans une
                              zone déjà occupée (distance à la population < problem.redundancy_tol)
    Mise à jour :
        p~_i = p_i exp(eta U_i) / sum_j p_j exp(eta U_j)
        p_i  = (1 - eps) p~_i + eps / K            (mutation : aucune stratégie ne disparaît)
    """

    def __init__(self, K, eta=2.0, eps=0.1, smooth=0.3, mu=0.0, congestion="none", name=None):
        super().__init__(K)
        if congestion not in ("none", "share", "redundancy"):
            raise ValueError("congestion doit valoir 'none', 'share' ou 'redundancy'")
        self.eta, self.eps, self.smooth = eta, eps, smooth
        self.mu, self.congestion = mu, congestion
        self.q = np.zeros(K)
        self.needs_redundancy = congestion == "redundancy"
        self.name = name or ("replicateur" if congestion == "none" else f"replicateur+cong-{congestion}")

    def update(self, mean_rewards, counts, redundancy):
        u = normalise_rewards(mean_rewards)
        used = ~np.isnan(u)
        self.q[used] = (1 - self.smooth) * self.q[used] + self.smooth * u[used]

        if self.congestion == "share":
            H = self.p ** 2
        elif self.congestion == "redundancy":
            H = self.p * np.nan_to_num(redundancy, nan=0.0)
        else:
            H = np.zeros(self.K)

        U = self.q - self.mu * H
        w = self.p * np.exp(self.eta * (U - U.max()))      # soustraction de max : stabilité numérique
        p_tilde = w / w.sum()
        self.p = (1 - self.eps) * p_tilde + self.eps / self.K