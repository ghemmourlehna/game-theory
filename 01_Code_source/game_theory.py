"""Jeu de congestion de Rosenthal entre AGENTS, et contrôleur d'AG fondé sur son équilibre de Nash.

Ce module est AJOUTÉ au projet : il ne modifie ni l'AG ni les contrôleurs existants.

MODÈLE (jeu de congestion à ressources « singletons », Rosenthal 1973)
    Joueurs     : M agents (M = n_agents, par exemple 12).
    Ressources  : les K opérateurs de mutation.
    Stratégie   : chaque agent choisit UN opérateur.
    Charge      : n_i = nombre d'agents qui ont choisi l'opérateur i.
    Coût        : c_i(n) = (1 - q_i) + beta * n / M      (affine, croissant avec la charge)
                  q_i = qualité de l'opérateur i (récompense normalisée et lissée, dans [-1, 1]).
    Coût d'un agent sur i : c_i(n_i). Chaque agent minimise son coût.

PROPRIÉTÉS (démontrées par Rosenthal, vérifiées numériquement par verify_game.py)
    - Potentiel exact : Phi(s) = somme_i somme_{k=1..n_i} c_i(k). Quand UN agent change d'opérateur,
      la variation de Phi est exactement la variation de son coût.
    - La dynamique de meilleure réponse (chaque agent passe à l'opérateur qui lui coûte le moins)
      fait décroître Phi strictement : elle s'arrête donc en un nombre fini de pas sur un
      équilibre de Nash en stratégies pures.
    - Prix de l'anarchie : coût social de l'équilibre / coût social optimal. Pour des coûts affines
      positifs, il est au plus 5/2 (Awerbuch, Azar, Epstein 2005 ; Christodoulou, Koutsoupias 2005 ;
      à vérifier avant citation).

COUPLAGE AVEC L'AG
    À chaque génération : (1) les qualités q_i sont mises à jour avec les récompenses des opérateurs,
    (2) le jeu est résolu (meilleure réponse jusqu'à l'équilibre de Nash), (3) les proportions
    d'agents n_i / M deviennent les probabilités de choix des opérateurs pour la génération suivante.
    Une mutation évolutionnaire (plancher eps / K) évite qu'un opérateur disparaisse.
"""
import numpy as np

from controllers import Controller, normalise_rewards


class CongestionGame:
    """Jeu de congestion de Rosenthal à ressources singletons, coûts affines c_i(n) = a_i + beta * n / M."""

    def __init__(self, base_cost, beta, n_agents):
        self.a = np.asarray(base_cost, dtype=float)
        self.beta = float(beta)
        self.M = int(n_agents)
        self.K = len(self.a)

    # ---- coûts et charges
    def cost(self, i, n):
        return self.a[i] + self.beta * n / self.M

    def loads(self, profile):
        return np.bincount(profile, minlength=self.K)

    def agent_cost(self, profile, agent):
        i = profile[agent]
        return self.cost(i, self.loads(profile)[i])

    def social_cost(self, profile):
        n = self.loads(profile)
        return float(sum(n[i] * self.cost(i, n[i]) for i in range(self.K) if n[i] > 0))

    # ---- potentiel de Rosenthal : Phi(s) = somme_i somme_{k=1..n_i} c_i(k)
    def potential(self, profile):
        n = self.loads(profile)
        return float(sum(self.a[i] * n[i] + self.beta / self.M * n[i] * (n[i] + 1) / 2.0 for i in range(self.K)))

    # ---- meilleure réponse d'un agent
    def deviation_costs(self, profile, agent):
        """Coût de l'agent s'il choisit chaque opérateur, les autres agents restant inchangés."""
        n = self.loads(profile)
        cur = profile[agent]
        return np.array([self.cost(j, n[j] + (0 if j == cur else 1)) for j in range(self.K)])

    def is_nash(self, profile, tol=1e-12):
        for agent in range(self.M):
            c = self.deviation_costs(profile, agent)
            if c.min() < c[profile[agent]] - tol:
                return False
        return True

    def best_response_dynamics(self, profile, rng, max_rounds=1000, tol=1e-12):
        """Applique des meilleures réponses successives.

        Retourne (profil, nombre_de_changements, converged, rounds).
        ``converged`` n'est vrai que si le profil final est effectivement un
        équilibre de Nash selon ``is_nash``. La limite max_rounds est une
        sécurité numérique : atteindre cette limite ne vaut PAS preuve
        d'équilibre.
        """
        profile = np.array(profile, dtype=int, copy=True)
        if profile.shape != (self.M,):
            raise ValueError(f"profile doit avoir la forme ({self.M},)")
        if np.any((profile < 0) | (profile >= self.K)):
            raise ValueError("Chaque stratégie du profil doit être comprise entre 0 et K-1.")
        if max_rounds < 0:
            raise ValueError("max_rounds doit être positif ou nul.")

        moves = 0
        rounds = 0
        converged = self.is_nash(profile, tol=tol)

        while not converged and rounds < max_rounds:
            rounds += 1
            changed = False
            for agent in rng.permutation(self.M):
                c = self.deviation_costs(profile, agent)
                best = int(np.argmin(c))
                if c[best] < c[profile[agent]] - tol:
                    profile[agent] = best
                    moves += 1
                    changed = True

            # Un balayage sans changement implique un équilibre ; on vérifie
            # explicitement la propriété plutôt que de l'inférer du seul arrêt.
            if not changed:
                break
            converged = self.is_nash(profile, tol=tol)

        # Vérification finale indépendante du motif de sortie de la boucle.
        converged = self.is_nash(profile, tol=tol)
        return profile, moves, converged, rounds

    # ---- optimum social (algorithme glouton exact : les coûts totaux n*c_i(n) sont convexes)
    def social_optimum(self):
        n = np.zeros(self.K, dtype=int)
        total = lambda i, m: m * self.cost(i, m) if m > 0 else 0.0
        for _ in range(self.M):
            marginal = [total(i, n[i] + 1) - total(i, n[i]) for i in range(self.K)]
            n[int(np.argmin(marginal))] += 1
        return n, float(sum(total(i, n[i]) for i in range(self.K)))

    def price_of_anarchy(self, profile):
        """Coût social de l'équilibre / coût social optimal (coûts supposés positifs)."""
        _, opt = self.social_optimum()
        return self.social_cost(profile) / opt if opt > 0 else float("nan")


class NashCongestionController(Controller):
    """Contrôleur d'opérateurs : les proportions d'agents à l'équilibre de Nash du jeu de congestion."""

    def __init__(self, K, n_agents=12, beta=0.3, eps=0.05, smooth=0.3, seed=12345, name="nash-congestion"):
        super().__init__(K)
        self.M = int(n_agents)
        self.beta, self.eps, self.smooth = float(beta), float(eps), float(smooth)
        self.rng = np.random.default_rng(seed)           # aléa propre au jeu (ordre des agents)
        self.profile = np.arange(self.M) % K             # départ : agents répartis équitablement
        self.q = np.zeros(K)
        self.name = name
        self.last_moves = 0
        self.last_rounds = 0
        self.last_converged = False

    def update(self, mean_rewards, counts, redundancy):
        u = normalise_rewards(mean_rewards)
        used = ~np.isnan(u)
        self.q[used] = (1 - self.smooth) * self.q[used] + self.smooth * u[used]
        game = CongestionGame(1.0 - self.q, self.beta, self.M)       # coût de base >= 0 car q <= 1
        (self.profile, self.last_moves, self.last_converged,
         self.last_rounds) = game.best_response_dynamics(self.profile, self.rng)

        if not self.last_converged:
            raise RuntimeError(
                "La dynamique de meilleures réponses n'a pas atteint un "
                f"équilibre de Nash en {self.last_rounds} balayages "
                f"({self.last_moves} changements). Augmenter max_rounds "
                "ou examiner les tolérances du jeu."
            )

        share = game.loads(self.profile) / self.M
        self.p = (1 - self.eps) * share + self.eps / self.K