"""
Evolutionary Algorithm (Genetic Algorithm) skeleton for TSP.

Stage 2 of the AIOD assessment. Uses permutation representation
with Order Crossover (OX) and inversion mutation.

You should understand, modify, and justify every operator and parameter.
"""

import numpy as np
from typing import List, Tuple, Optional
import sys
sys.path.append("..")
from tsp_utils import tour_length, random_tour


def order_crossover(parent1: List[int], parent2: List[int], rng: np.random.Generator) -> List[int]:
    """Order Crossover (OX) for permutations.

    Preserves the relative order of cities from one parent while
    filling the rest from the other parent.
    """
    n = len(parent1)
    # Choose two cut points
    a, b = sorted(rng.integers(0, n, size=2))
    
    child = [-1] * n
    # Copy segment from parent1
    child[a:b+1] = parent1[a:b+1]
    
    # Fill remaining positions with cities from parent2 in order
    p2_remaining = [city for city in parent2 if city not in child]
    idx = 0
    for i in range(n):
        if child[i] == -1:
            child[i] = p2_remaining[idx]
            idx += 1
    return child


def inversion_mutation(tour: List[int], rng: np.random.Generator) -> List[int]:
    """Inversion mutation (2-opt style): reverse a random segment."""
    n = len(tour)
    i, k = sorted(rng.integers(0, n, size=2))
    mutated = tour[:]
    mutated[i:k+1] = mutated[i:k+1][::-1]
    return mutated


def tournament_selection(population: List[List[int]], fitnesses: List[float],
                         k: int, rng: np.random.Generator) -> List[int]:
    """Tournament selection: pick the best of k random individuals."""
    indices = rng.choice(len(population), size=k, replace=False)
    best_idx = min(indices, key=lambda i: fitnesses[i])
    return population[best_idx][:]


class GeneticAlgorithmTSP:
    """Genetic Algorithm for the Travelling Salesman Problem."""

    def __init__(
        self,
        dist_matrix: np.ndarray,
        population_size: int = 50,
        generations: int = 200,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.2,
        tournament_size: int = 3,
        elitism: int = 2,
        seed: Optional[int] = None,
    ):
        self.dist_matrix = dist_matrix
        self.n = dist_matrix.shape[0]
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elitism = elitism
        self.rng = np.random.default_rng(seed)

    def initialise_population(self) -> List[List[int]]:
        """Create initial population of random tours."""
        return [random_tour(self.n, self.rng) for _ in range(self.population_size)]

    def evaluate(self, population: List[List[int]]) -> List[float]:
        """Return list of tour lengths (lower is better)."""
        return [tour_length(tour, self.dist_matrix) for tour in population]

    def run(self, initial_population: Optional[List[List[int]]] = None) -> Tuple[List[int], float, list]:
        """Run the genetic algorithm.

        Returns:
            best_tour, best_length, history (best length per generation)
        """
        if initial_population is None:
            population = self.initialise_population()
        else:
            population = [ind[:] for ind in initial_population]

        fitnesses = self.evaluate(population)
        best_idx = int(np.argmin(fitnesses))
        best_tour = population[best_idx][:]
        best_length = fitnesses[best_idx]
        history = [best_length]

        for gen in range(self.generations):
            # Elitism: keep the best individuals
            elite_indices = np.argsort(fitnesses)[:self.elitism]
            new_population = [population[i][:] for i in elite_indices]

            while len(new_population) < self.population_size:
                # Selection
                parent1 = tournament_selection(population, fitnesses, self.tournament_size, self.rng)
                parent2 = tournament_selection(population, fitnesses, self.tournament_size, self.rng)

                # Crossover
                if self.rng.random() < self.crossover_rate:
                    child = order_crossover(parent1, parent2, self.rng)
                else:
                    child = parent1[:]

                # Mutation
                if self.rng.random() < self.mutation_rate:
                    child = inversion_mutation(child, self.rng)

                new_population.append(child)

            population = new_population
            fitnesses = self.evaluate(population)

            # Update global best
            gen_best_idx = int(np.argmin(fitnesses))
            if fitnesses[gen_best_idx] < best_length:
                best_tour = population[gen_best_idx][:]
                best_length = fitnesses[gen_best_idx]

            history.append(best_length)

        return best_tour, best_length, history


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from tsp_utils import load_cities, compute_distance_matrix

    df = load_cities("data/cities.csv")
    dist = compute_distance_matrix(df)

    ga = GeneticAlgorithmTSP(
        dist_matrix=dist,
        population_size=40,
        generations=150,
        crossover_rate=0.85,
        mutation_rate=0.25,
        tournament_size=3,
        elitism=2,
        seed=42,
    )

    best_tour, best_len, hist = ga.run()
    print(f"Best length found: {best_len:.2f}")
    print(f"Generations recorded: {len(hist)}")
