"""
Particle Swarm Optimization (PSO) for hyperparameter tuning.
"""

import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


class PSOOptimizer:
    """
    Particle Swarm Optimization for ML hyperparameter tuning.

    Each particle represents a candidate set of hyperparameters.
    The swarm explores the search space to maximize cross-validated accuracy.
    """

    def __init__(self, n_particles=10, n_iterations=20, w=0.7, c1=1.5, c2=1.5,
                 random_state=42):
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.w = w      # inertia weight
        self.c1 = c1    # cognitive coefficient
        self.c2 = c2    # social coefficient
        self.random_state = random_state

    def _initialize_particles(self, bounds):
        """Initialize particle positions and velocities."""
        rng = np.random.RandomState(self.random_state)
        n_dims = len(bounds)

        lb = np.array([b[0] for b in bounds])
        ub = np.array([b[1] for b in bounds])

        positions = rng.uniform(lb, ub, (self.n_particles, n_dims))
        velocities = rng.uniform(-(ub - lb) * 0.1, (ub - lb) * 0.1,
                                 (self.n_particles, n_dims))
        return positions, velocities, lb, ub

    def optimize(self, objective_fn, bounds, param_types=None):
        """
        Run PSO optimization.

        Args:
            objective_fn: Function that takes a parameter array and returns a score (higher is better)
            bounds: List of (min, max) tuples for each parameter
            param_types: List of types ('int' or 'float') for each parameter

        Returns:
            best_params: Best parameter array found
            best_score: Best score achieved
            history: List of best scores per iteration
        """
        param_types = param_types or ['float'] * len(bounds)
        positions, velocities, lb, ub = self._initialize_particles(bounds)
        rng = np.random.RandomState(self.random_state + 1)

        # Initialize personal and global bests
        p_best_pos = positions.copy()
        p_best_scores = np.full(self.n_particles, -np.inf)
        g_best_pos = positions[0].copy()
        g_best_score = -np.inf
        history = []

        for iteration in range(self.n_iterations):
            for i in range(self.n_particles):
                # Convert to correct types
                params = self._apply_types(positions[i], param_types)
                score = objective_fn(params)

                # Update personal best
                if score > p_best_scores[i]:
                    p_best_scores[i] = score
                    p_best_pos[i] = positions[i].copy()

                # Update global best
                if score > g_best_score:
                    g_best_score = score
                    g_best_pos = positions[i].copy()

            # Update velocities and positions
            r1 = rng.random((self.n_particles, len(bounds)))
            r2 = rng.random((self.n_particles, len(bounds)))

            velocities = (
                self.w * velocities
                + self.c1 * r1 * (p_best_pos - positions)
                + self.c2 * r2 * (g_best_pos - positions)
            )
            positions = positions + velocities
            positions = np.clip(positions, lb, ub)

            history.append(g_best_score)
            print(f"  PSO Iteration {iteration + 1}/{self.n_iterations} | "
                  f"Best Score: {g_best_score:.4f}")

        best_params = self._apply_types(g_best_pos, param_types)
        return best_params, g_best_score, history

    @staticmethod
    def _apply_types(params, param_types):
        """Convert parameters to specified types."""
        result = []
        for val, ptype in zip(params, param_types):
            result.append(int(round(val)) if ptype == 'int' else float(val))
        return result


def optimize_random_forest(X, y, n_particles=10, n_iterations=15, cv=3):
    """Optimize Random Forest hyperparameters using PSO."""
    bounds = [
        (50, 500),      # n_estimators
        (3, 30),        # max_depth
        (2, 20),        # min_samples_split
        (1, 10),        # min_samples_leaf
    ]
    param_types = ['int', 'int', 'int', 'int']

    def objective(params):
        model = RandomForestClassifier(
            n_estimators=params[0],
            max_depth=params[1],
            min_samples_split=params[2],
            min_samples_leaf=params[3],
            random_state=42,
            n_jobs=-1,
        )
        scores = cross_val_score(model, X, y, cv=cv, scoring='f1_macro', n_jobs=-1)
        return scores.mean()

    print("Optimizing Random Forest with PSO...")
    pso = PSOOptimizer(n_particles=n_particles, n_iterations=n_iterations)
    best_params, best_score, history = pso.optimize(objective, bounds, param_types)

    param_names = ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf']
    best_dict = dict(zip(param_names, best_params))
    print(f"\nBest RF params: {best_dict}")
    print(f"Best F1-macro: {best_score:.4f}")
    return best_dict, best_score, history


def optimize_xgboost(X, y, n_particles=10, n_iterations=15, cv=3):
    """Optimize XGBoost hyperparameters using PSO."""
    bounds = [
        (50, 500),       # n_estimators
        (3, 15),         # max_depth
        (0.01, 0.3),     # learning_rate
        (0.5, 1.0),      # subsample
        (0.5, 1.0),      # colsample_bytree
    ]
    param_types = ['int', 'int', 'float', 'float', 'float']

    def objective(params):
        model = XGBClassifier(
            n_estimators=params[0],
            max_depth=params[1],
            learning_rate=params[2],
            subsample=params[3],
            colsample_bytree=params[4],
            random_state=42,
            n_jobs=-1,
            eval_metric='logloss',
        )
        scores = cross_val_score(model, X, y, cv=cv, scoring='f1_macro', n_jobs=-1)
        return scores.mean()

    print("Optimizing XGBoost with PSO...")
    pso = PSOOptimizer(n_particles=n_particles, n_iterations=n_iterations)
    best_params, best_score, history = pso.optimize(objective, bounds, param_types)

    param_names = ['n_estimators', 'max_depth', 'learning_rate', 'subsample', 'colsample_bytree']
    best_dict = dict(zip(param_names, best_params))
    print(f"\nBest XGBoost params: {best_dict}")
    print(f"Best F1-macro: {best_score:.4f}")
    return best_dict, best_score, history
