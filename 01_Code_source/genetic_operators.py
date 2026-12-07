"""Opérateurs génétiques : TSP (permutations) et optimisation continue (vecteurs réels).

Convention : chaque mutation a la signature  mutation(solution, rng) -> nouvelle solution
(la solution d'entrée n'est jamais modifiée en place).
"""
import numpy as np


def _two_distinct(n, rng):
    """Deux indices distincts dans [0, n) (plus rapide que rng.choice)."""
    i = int(rng.integers(n))
    j = int(rng.integers(n - 1))
    if j >= i:
        j += 1
    return i, j


# --------------------------------------------------------------------------- #
# TSP : mutations sur permutations
# --------------------------------------------------------------------------- #
def swap_mutation(tour, rng):
    """Échange deux villes."""
    t = tour.copy()
    i, j = _two_distinct(len(t), rng)
    t[i], t[j] = t[j], t[i]
    return t


def inversion_mutation(tour, rng):
    """Inverse un segment de la tournée (équivalent à un mouvement 2-opt aléatoire)."""
    t = tour.copy()
    i, j = sorted(_two_distinct(len(t), rng))
    t[i:j + 1] = t[i:j + 1][::-1]
    return t


def insertion_mutation(tour, rng):
    """Retire une ville et la réinsère ailleurs."""
    i, j = _two_distinct(len(tour), rng)
    city = tour[i]
    return np.insert(np.delete(tour, i), j, city)


def order_crossover(p1, p2, rng):
    """OX simplifié : copie un segment de p1, complète avec les villes restantes dans l'ordre de p2."""
    n = len(p1)
    a, b = sorted(_two_distinct(n, rng))
    child = np.empty(n, dtype=p1.dtype)
    child[a:b + 1] = p1[a:b + 1]
    rest = p2[~np.isin(p2, p1[a:b + 1])]
    free = np.concatenate([np.arange(0, a), np.arange(b + 1, n)])
    child[free] = rest
    return child


# --------------------------------------------------------------------------- #
# Continu : mutations gaussiennes, réinitialisation, croisement arithmétique
# --------------------------------------------------------------------------- #
def make_gaussian_mutation(sigma_rel, low, high):
    """Perturbation gaussienne d'une coordonnée, d'écart-type sigma_rel * (high - low)."""
    def mutation(x, rng):
        y = x.copy()
        j = int(rng.integers(len(y)))
        y[j] += sigma_rel * (high[j] - low[j]) * rng.standard_normal()
        y[j] = min(high[j], max(low[j], y[j]))
        return y
    return mutation


def make_reset_mutation(low, high):
    """Réinitialise une coordonnée uniformément dans ses bornes (exploration forte)."""
    def mutation(x, rng):
        y = x.copy()
        j = int(rng.integers(len(y)))
        y[j] = rng.uniform(low[j], high[j])
        return y
    return mutation


def arithmetic_crossover(a, b, rng):
    lam = rng.random()
    return lam * a + (1.0 - lam) * b

def double_bridge(tour, rng):
    """Four nonempty segments, reordered by a non-2-opt perturbation."""
    if len(tour)<8:
        return inversion_mutation(tour,rng)
    a,b,c=sorted(rng.choice(np.arange(1,len(tour)),3,replace=False))
    return np.concatenate((tour[:a],tour[c:],tour[b:c],tour[a:b]))


def differential_trial(pop, target, low, high, rng, F=.6, CR=.9):
    """DE/rand/1/bin, distinct donors excluding target."""
    ids=np.delete(np.arange(len(pop)),target)
    if len(ids)<3:
        return np.clip(pop[target]+rng.normal(0,.1,len(low))*(high-low),low,high)
    a,b,c=rng.choice(ids,3,replace=False)
    donor=pop[a]+F*(pop[b]-pop[c]); mask=rng.random(len(low))<CR
    mask[rng.integers(len(low))]=True
    return np.clip(np.where(mask,donor,pop[target]),low,high)
