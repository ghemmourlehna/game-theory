"""Algorithme génétique générique dont le choix de la mutation est piloté par un contrôleur.

- Budget compté en ÉVALUATIONS (une seule évaluation par descendant, après mutation).
- Récompense d'un descendant, sans évaluation supplémentaire :
      r = (moyenne des fitness des deux parents - fitness du descendant) / étendue de la population
  bornée à [-1, 1]  (minimisation : r > 0 signifie « meilleur que ses parents »).
- Redondance (seulement si le contrôleur la demande) : un descendant est redondant s'il est à moins de
  problem.redundancy_tol d'un individu de la population ; son coût est compté dans game_time.
- Élitisme : le meilleur individu est conservé à chaque génération.
"""
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class GAResult:
    best_f: float
    best_solution: np.ndarray
    evals: int
    history: np.ndarray         # (générations, 2) : [évaluations, meilleur coût]
    probs_history: np.ndarray   # (générations, K) : probabilités des opérateurs
    total_time: float
    game_time: float            # temps passé dans le contrôleur (probs + update)


def tournament_select(fit, n_pairs, size, rng):
    """Sélection par tournoi, vectorisée : renvoie (n_pairs, 2) indices de parents."""
    cand = rng.integers(0, len(fit), size=(n_pairs, 2, size))
    winners = fit[cand].argmin(axis=2)
    return np.take_along_axis(cand, winners[..., None], axis=2)[..., 0]


def run_ga(problem, controller, seed, budget, pop_size=50, tournament=3, pc=0.9, credit="mean"):
    """credit : crédit attribué à chaque opérateur par génération (rôle : signal envoyé au contrôleur)
        'mean'    : récompense moyenne de ses descendants (défaut)
        'max'     : meilleure récompense de ses descendants (valeur extrême : les rares gros gains comptent)
        'success' : part de ses descendants meilleurs que la moyenne de leurs parents
    """
    if credit not in ("mean", "max", "success"):
        raise ValueError("credit doit valoir 'mean', 'max' ou 'success'")
    rng = np.random.default_rng(seed)
    t_start = time.perf_counter()
    game_time = 0.0
    K = len(problem.mutations)

    pop = [problem.random_solution(rng) for _ in range(pop_size)]
    fit = np.array([problem.evaluate(s) for s in pop])
    evals = pop_size
    n_child = pop_size - 1
    history, probs_history = [], []

    while evals < budget:
        n_child = min(pop_size - 1, budget - evals)
        elite = int(fit.argmin())
        history.append((evals, fit[elite]))

        t0 = time.perf_counter()
        p = controller.probs().copy()
        game_time += time.perf_counter() - t0
        probs_history.append(p)

        ops = rng.choice(K, size=n_child, p=p)
        parents = tournament_select(fit, n_child, tournament, rng)
        spread = fit.max() - fit.min() + 1e-12
        need_red = getattr(controller, "needs_redundancy", False)
        if need_red:
            t0 = time.perf_counter()
            ctx = problem.prepare(pop)
            game_time += time.perf_counter() - t0

        children = []
        child_fit = np.empty(n_child)
        reward = np.empty(n_child)
        dup = np.zeros(n_child)
        for c in range(n_child):
            ia, ib = parents[c]
            if rng.random() < pc:
                child = problem.crossover(pop[ia], pop[ib], rng)
            else:
                child = pop[ia].copy()
            child = problem.mutations[ops[c]](child, rng)
            f = problem.evaluate(child)
            reward[c] = np.clip((0.5 * (fit[ia] + fit[ib]) - f) / spread, -1.0, 1.0)
            if need_red:
                t0 = time.perf_counter()
                dup[c] = problem.min_distance(child, ctx) < problem.redundancy_tol
                game_time += time.perf_counter() - t0
            children.append(child)
            child_fit[c] = f
        evals += n_child

        # Statistiques par opérateur, puis un seul appel au contrôleur
        counts = np.bincount(ops, minlength=K)
        with np.errstate(invalid="ignore", divide="ignore"):
            if credit == "mean":
                mean_reward = np.where(counts > 0, np.bincount(ops, weights=reward, minlength=K) / counts, np.nan)
            elif credit == "max":
                best = np.full(K, -np.inf)
                np.maximum.at(best, ops, reward)
                mean_reward = np.where(counts > 0, best, np.nan)
            else:
                wins = np.bincount(ops, weights=(reward > 0).astype(float), minlength=K)
                mean_reward = np.where(counts > 0, wins / counts, np.nan)
            redundancy = np.where(counts > 0, np.bincount(ops, weights=dup, minlength=K) / counts, np.nan)
        t0 = time.perf_counter()
        controller.update(mean_reward, counts, redundancy)
        game_time += time.perf_counter() - t0

        pop = [pop[elite]] + children
        fit = np.concatenate(([fit[elite]], child_fit))

    best = int(fit.argmin())
    history.append((evals, fit[best]))
    return GAResult(
        best_f=float(fit[best]),
        best_solution=pop[best],
        evals=evals,
        history=np.array(history),
        probs_history=np.array(probs_history),
        total_time=time.perf_counter() - t_start,
        game_time=game_time,
    )