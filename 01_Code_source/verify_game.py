"""Vérifie que le composant « théorie des jeux » (controllers.ReplicatorMutator) correspond à la théorie.

    python verify_game.py

Test 1 : un pas de la dynamique de réplicateur exponentielle  x_i' = x_i exp(eta U_i) / somme_j x_j exp(eta U_j)
Test 2 : avec une pénalité de congestion H_i = p_i^2 et des gains constants q_i, le jeu est « stable » :
         son équilibre intérieur vérifie  q_i - mu p_i^2 = lambda  pour toutes les stratégies présentes ;
         on compare l'équilibre calculé analytiquement à la valeur vers laquelle la dynamique converge.
Test 3 : la mutation (plancher eps/K) empêche une stratégie dominée de disparaître.
Test 4 : jeu de congestion de Rosenthal entre agents (game_theory.py) : potentiel exact, meilleure
         réponse -> équilibre de Nash en nombre fini de pas, prix de l'anarchie <= 5/2.
Test 5 : le contrôleur « nash-congestion » retrouve l'équilibre continu prédit par la théorie.
"""
import numpy as np

from controllers import ReplicatorMutator
from game_theory import CongestionGame, NashCongestionController

K = 3
counts = np.ones(K, dtype=int)
no_red = np.zeros(K)


def test_replicator_step():
    x = np.array([0.5, 0.3, 0.2])
    U = np.array([0.5, 1.0, 0.75])          # max |U| = 1 : la normalisation du contrôleur ne change rien
    ctrl = ReplicatorMutator(K, eta=1.0, eps=0.0, smooth=1.0, mu=0.0)
    ctrl.p = x.copy()
    ctrl.update(U, counts, no_red)
    expected = x * np.exp(U) / np.sum(x * np.exp(U))
    print("Test 1 : un pas de réplicateur exponentiel")
    print("  code      :", np.round(ctrl.p, 4))
    print("  théorie   :", np.round(expected, 4))
    print("  écart max : %.2e" % np.max(np.abs(ctrl.p - expected)))
    assert np.allclose(ctrl.p, expected)


def analytic_equilibrium(q, mu):
    """Résout q_i - mu x_i^2 = lambda avec somme x_i = 1, x_i >= 0 (dichotomie sur lambda)."""
    lo, hi = -50.0, float(np.max(q))
    for _ in range(200):
        lam = 0.5 * (lo + hi)
        total = np.sum(np.sqrt(np.maximum(0.0, (q - lam) / mu)))
        lo, hi = (lam, hi) if total > 1.0 else (lo, lam)
    lam = 0.5 * (lo + hi)
    return np.sqrt(np.maximum(0.0, (q - lam) / mu)), lam


def test_congestion_equilibrium():
    q = np.array([1.0, 0.9, 0.5])           # gains constants (max = 1 : inchangés par la normalisation)
    mu = 0.5
    ctrl = ReplicatorMutator(K, eta=0.5, eps=0.0, smooth=1.0, mu=mu, congestion="share")
    for _ in range(20000):
        ctrl.update(q, counts, no_red)
    x_star, lam = analytic_equilibrium(q, mu)
    print("\nTest 2 : équilibre du jeu avec congestion (U_i = q_i - mu p_i^2, q = %s, mu = %.1f)" % (q, mu))
    print("  dynamique (code) :", np.round(ctrl.p, 4))
    print("  équilibre théorique :", np.round(x_star, 4), "  (lambda = %.4f)" % lam)
    print("  gains à l'équilibre q_i - mu p_i^2 :", np.round(q - mu * ctrl.p ** 2, 4),
          "-> égaux pour les stratégies présentes")
    print("  écart max : %.2e" % np.max(np.abs(ctrl.p - x_star)))
    assert np.allclose(ctrl.p, x_star, atol=1e-3)


def test_mutation_floor():
    eps = 0.1
    ctrl = ReplicatorMutator(K, eta=3.0, eps=eps, smooth=1.0, mu=0.0)
    for _ in range(300):
        ctrl.update(np.array([1.0, 0.2, -0.5]), counts, no_red)
    print("\nTest 3 : plancher de mutation (eps = %.2f, plancher eps/K = %.4f)" % (eps, eps / K))
    print("  proportions finales :", np.round(ctrl.p, 4))
    assert ctrl.p.min() >= eps / K - 1e-12


def test_rosenthal_game():
    rng = np.random.default_rng(0)
    max_pot_err, total_moves, nash_ok, poa_max, n_improving = 0.0, 0, True, 0.0, 0
    for _ in range(300):
        k = 4
        m = int(rng.integers(4, 30))
        q = rng.uniform(-1.0, 1.0, k)
        game = CongestionGame(1.0 - q, rng.uniform(0.05, 2.0), m)        # coûts de base >= 0
        profile = rng.integers(0, k, m)
        for agent in rng.permutation(m):                                  # déviations améliorantes une à une
            c = game.deviation_costs(profile, agent)
            best = int(np.argmin(c))
            if c[best] < c[profile[agent]] - 1e-12:
                phi0, cost0 = game.potential(profile), game.agent_cost(profile, agent)
                new = profile.copy()
                new[agent] = best
                d_phi = game.potential(new) - phi0
                d_cost = game.agent_cost(new, agent) - cost0
                max_pot_err = max(max_pot_err, abs(d_phi - d_cost))
                assert d_phi < 0                                          # le potentiel décroît strictement
                n_improving += 1
                profile = new
        eq, moves, converged, rounds = game.best_response_dynamics(profile, rng)
        total_moves += moves
        nash_ok = nash_ok and converged and game.is_nash(eq)
        poa_max = max(poa_max, game.price_of_anarchy(eq))
    print("\nTest 4 : jeu de congestion de Rosenthal entre agents (300 jeux aléatoires, 4 opérateurs)")
    print("  déviations améliorantes testées : %d" % n_improving)
    print("  erreur max |variation du potentiel - variation du coût de l'agent| : %.2e" % max_pot_err)
    print("  tous les profils retournés sont explicitement vérifiés comme Nash :", nash_ok)
    print("  prix de l'anarchie maximal observé : %.3f   (borne théorique 5/2 = 2.5)" % poa_max)
    assert max_pot_err < 1e-9 and nash_ok and poa_max <= 2.5 + 1e-9

    # Test de garde : une limite nulle ne doit jamais être présentée comme
    # une convergence si le profil initial n'est pas un équilibre.
    guard_game = CongestionGame([0.0, 1.0], beta=0.1, n_agents=2)
    initial = np.array([1, 1], dtype=int)
    _, _, converged, rounds = guard_game.best_response_dynamics(
        initial, np.random.default_rng(123), max_rounds=0
    )
    print("  garde max_rounds=0 : converged =", converged, ", rounds =", rounds)
    assert not converged and rounds == 0


def test_nash_controller():
    q = np.array([1.0, 0.9, 0.5])
    beta, m = 0.3, 24
    ctrl = NashCongestionController(K, n_agents=m, beta=beta, eps=0.0, smooth=1.0)
    for _ in range(5):
        ctrl.update(q, counts, no_red)
    share = np.bincount(ctrl.profile, minlength=K) / m
    lo, hi = -50.0, float(q.max())                                         # équilibre continu : q_i - beta x_i = lambda
    for _ in range(200):
        lam = 0.5 * (lo + hi)
        lo, hi = (lam, hi) if np.sum(np.maximum(0.0, (q - lam) / beta)) > 1.0 else (lo, lam)
    x_star = np.maximum(0.0, (q - 0.5 * (lo + hi)) / beta)
    print("\nTest 5 : contrôleur nash-congestion (q = %s, beta = %.1f, %d agents)" % (q, beta, m))
    print("  proportions d'agents à l'équilibre de Nash :", np.round(share, 4))
    print("  équilibre théorique du jeu continu        :", np.round(x_star, 4))
    assert np.max(np.abs(share - x_star)) <= 1.0 / m + 1e-9              # à la quantification 1/M près


if __name__ == "__main__":
    test_replicator_step()
    test_congestion_equilibrium()
    test_mutation_floor()
    test_rosenthal_game()
    test_nash_controller()
    print("\nTous les tests sont réussis : le composant jeu suit les équations de la théorie.")