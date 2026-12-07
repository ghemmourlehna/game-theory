"""Problèmes d'optimisation (minimisation).

Chaque problème fournit :
    random_solution(rng), evaluate(s), crossover(a, b, rng),
    mutations (liste de fonctions), op_names, prepare/min_distance (redondance), optimum (ou None).
"""
import numpy as np

import genetic_operators as ops


class Problem:
    name = "problem"
    op_names = []
    optimum = None
    mutations = []

    def random_solution(self, rng):
        raise NotImplementedError

    def evaluate(self, s):
        raise NotImplementedError

    def crossover(self, a, b, rng):
        raise NotImplementedError

    # --- mesure de redondance (utilisée seulement par la congestion 'redundancy') ---
    redundancy_tol = 0.0

    def prepare(self, pop):
        """Pré-calcul sur la population courante (une fois par génération)."""
        raise NotImplementedError

    def min_distance(self, child, ctx):
        """Distance normalisée [0, 1] entre un descendant et l'individu le plus proche de la population."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# TSP
# --------------------------------------------------------------------------- #
class TSP(Problem):
    op_names = ["swap", "inversion", "insertion"]

    def __init__(self, coords, name="tsp", optimum=None, rounding=False):
        self.coords = np.asarray(coords, dtype=float)
        self.n = len(self.coords)
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=-1))
        if rounding:                      # convention TSPLIB EUC_2D : arrondi à l'entier le plus proche
            dist = np.floor(dist + 0.5)
        self.dist = dist
        self.name = name
        self.optimum = optimum
        self.mutations = [ops.swap_mutation, ops.inversion_mutation, ops.insertion_mutation]
        self.redundancy_tol = 3.0 / self.n    # <= 3 arêtes différentes d'un individu existant

    @classmethod
    def random(cls, n, seed=0):
        rng = np.random.default_rng(seed)
        return cls(rng.uniform(0, 100, size=(n, 2)), name=f"tsp_random{n}_s{seed}")

    @classmethod
    def from_tsplib(cls, path, optimum=None):
        """Lit un fichier TSPLIB avec EDGE_WEIGHT_TYPE : EUC_2D (eil51, berlin52, kroA100...)."""
        coords, in_coords, name, wtype = [], False, None, None
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("NAME"):
                    name = line.split(":")[1].strip()
                elif line.startswith("EDGE_WEIGHT_TYPE"):
                    wtype = line.split(":")[1].strip()
                elif line.startswith("NODE_COORD_SECTION"):
                    in_coords = True
                elif line.startswith("EOF"):
                    break
                elif in_coords:
                    _, x, y = line.split()[:3]
                    coords.append((float(x), float(y)))
        if wtype != "EUC_2D":
            raise ValueError(f"Type de distance non géré : {wtype} (seul EUC_2D est supporté)")
        return cls(coords, name=name or path, optimum=optimum, rounding=True)

    def random_solution(self, rng):
        return rng.permutation(self.n)

    def evaluate(self, tour):
        return float(self.dist[tour, np.roll(tour, -1)].sum())

    def crossover(self, a, b, rng):
        return ops.order_crossover(a, b, rng)

    def prepare(self, pop):
        P = np.asarray(pop)
        rows = np.arange(len(P))[:, None]
        succ, pred = np.empty_like(P), np.empty_like(P)
        succ[rows, P] = np.roll(P, -1, axis=1)     # succ[j, c] = successeur de la ville c dans la tournée j
        pred[rows, P] = np.roll(P, 1, axis=1)
        return succ, pred

    def min_distance(self, child, ctx):
        succ, pred = ctx
        sc = np.empty_like(child)
        sc[child] = np.roll(child, -1)
        shared = ((succ == sc) | (pred == sc)).sum(axis=1)   # arêtes du descendant présentes dans chaque tournée
        return float(1.0 - shared.max() / self.n)

    def is_valid(self, tour):
        return len(tour) == self.n and len(np.unique(tour)) == self.n


# --------------------------------------------------------------------------- #
# Continu
# --------------------------------------------------------------------------- #
def rastrigin(x):
    return float(10.0 * len(x) + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))


def rosenbrock(x):
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def ackley(x):
    d = len(x)
    return float(-20.0 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / d))
                 - np.exp(np.sum(np.cos(2.0 * np.pi * x)) / d) + 20.0 + np.e)


def griewank(x):
    i = np.arange(1, len(x) + 1)
    return float(1.0 + np.sum(x ** 2) / 4000.0 - np.prod(np.cos(x / np.sqrt(i))))


def schwefel(x):
    return float(418.9828872724338 * len(x) - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


def levy(x):
    w = 1.0 + (x - 1.0) / 4.0
    term1 = np.sin(np.pi * w[0]) ** 2
    term2 = np.sum((w[:-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * w[:-1] + 1.0) ** 2))
    term3 = (w[-1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * w[-1]) ** 2)
    return float(term1 + term2 + term3)


def zakharov(x):
    s2 = np.sum(0.5 * np.arange(1, len(x) + 1) * x)
    return float(np.sum(x ** 2) + s2 ** 2 + s2 ** 4)


def alpine1(x):
    return float(np.sum(np.abs(x * np.sin(x) + 0.1 * x)))


def dixon_price(x):
    i = np.arange(2, len(x) + 1)
    return float((x[0] - 1.0) ** 2 + np.sum(i * (2.0 * x[1:] ** 2 - x[:-1]) ** 2))


def sum_powers(x):
    return float(np.sum(np.abs(x) ** (np.arange(1, len(x) + 1) + 1)))


class Continuous(Problem):
    op_names = ["gauss_petit", "gauss_grand", "reset"]

    def __init__(self, func, dim, low, high, name, sigma_small=0.01, sigma_large=0.10):
        self.func = func
        self.dim = dim
        self.low = np.full(dim, float(low))
        self.high = np.full(dim, float(high))
        self.name = name
        self.optimum = 0.0
        self.mutations = [
            ops.make_gaussian_mutation(sigma_small, self.low, self.high),
            ops.make_gaussian_mutation(sigma_large, self.low, self.high),
            ops.make_reset_mutation(self.low, self.high),
        ]
        self.redundancy_tol = 0.0015              # écart moyen normalisé (en fraction de la plage)

    def random_solution(self, rng):
        return rng.uniform(self.low, self.high)

    def evaluate(self, x):
        return self.func(x)

    def crossover(self, a, b, rng):
        return ops.arithmetic_crossover(a, b, rng)

    def prepare(self, pop):
        return np.asarray(pop)

    def min_distance(self, child, ctx):
        return float(np.min(np.mean(np.abs(ctx - child) / (self.high - self.low), axis=1)))


def make_rastrigin(dim=10):
    return Continuous(rastrigin, dim, -5.12, 5.12, f"rastrigin_d{dim}")


def make_rosenbrock(dim=10):
    return Continuous(rosenbrock, dim, -5.0, 10.0, f"rosenbrock_d{dim}")


def make_ackley(dim=10):
    return Continuous(ackley, dim, -32.768, 32.768, f"ackley_d{dim}")


def make_griewank(dim=10):
    return Continuous(griewank, dim, -600.0, 600.0, f"griewank_d{dim}")


# Fonctions du TEST final (avec Rastrigin et Rosenbrock). Ackley et Griewank restent réservées au réglage.
def make_schwefel(dim=10):
    return Continuous(schwefel, dim, -500.0, 500.0, f"schwefel_d{dim}")


def make_levy(dim=10):
    return Continuous(levy, dim, -10.0, 10.0, f"levy_d{dim}")


def make_zakharov(dim=10):
    return Continuous(zakharov, dim, -5.0, 10.0, f"zakharov_d{dim}")


def make_alpine1(dim=10):
    return Continuous(alpine1, dim, -10.0, 10.0, f"alpine1_d{dim}")


def make_dixon_price(dim=10):
    return Continuous(dixon_price, dim, -10.0, 10.0, f"dixon_price_d{dim}")


def make_sum_powers(dim=10):
    return Continuous(sum_powers, dim, -1.0, 1.0, f"sum_powers_d{dim}")