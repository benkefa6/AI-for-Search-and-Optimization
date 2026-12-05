"""
Tabu Search skeleton for TSP (AIOD assessment - Stage 1).

This is a clear, modular starting point. You should understand every part,
adjust the neighbourhood, tabu strategy, and parameters, and add your own
comments/justifications.

Uses functions from tsp_utils.py.
"""

import numpy as np
from typing import List, Tuple, Optional
from collections import deque
import sys
sys.path.append("..")  # allow import from src when running from notebooks
from tsp_utils import tour_length, random_tour


def two_opt_swap(tour: List[int], i: int, k: int) -> List[int]:
    """Perform a 2-opt move: reverse the segment between i and k.

    Args:
        tour: Current tour (list of city indices).
        i, k: Indices defining the segment to reverse (i < k).

    Returns:
        New tour after the 2-opt reversal.
    """
    # TODO: Make sure you understand why reversing a segment is a valid
    # neighbourhood move for TSP (it preserves the permutation property).
    new_tour = tour[:i] + tour[i:k+1][::-1] + tour[k+1:]
    return new_tour


def generate_neighbours(tour: List[int], max_neighbours: int = 100) -> List[Tuple[List[int], Tuple[int, int]]]:
    """Generate a set of 2-opt neighbours.

    Returns list of (new_tour, move) where move = (i, k) is the segment reversed.
    Limits the number of neighbours for speed (you can sample or take all).
    """
    n = len(tour)
    neighbours = []
    # Simple sampling of possible 2-opt moves
    for _ in range(max_neighbours):
        i = np.random.randint(0, n - 1)
        k = np.random.randint(i + 1, n)
        new_tour = two_opt_swap(tour, i, k)
        neighbours.append((new_tour, (i, k)))
    return neighbours


class TabuSearchTSP:
    """Tabu Search for the Travelling Salesman Problem."""

    def __init__(
        self,
        dist_matrix: np.ndarray,
        tabu_tenure: int = 10,
        max_iterations: int = 1000,
        max_no_improve: int = 200,
        neighbourhood_size: int = 100,
        seed: Optional[int] = None,
    ):
        self.dist_matrix = dist_matrix
        self.n = dist_matrix.shape[0]
        self.tabu_tenure = tabu_tenure
        self.max_iterations = max_iterations
        self.max_no_improve = max_no_improve
        self.neighbourhood_size = neighbourhood_size
        self.rng = np.random.default_rng(seed)

        # Tabu list stores recent moves (i, k) that are forbidden
        self.tabu_list = deque(maxlen=tabu_tenure)

    def is_tabu(self, move: Tuple[int, int]) -> bool:
        """Check if a move is currently tabu."""
        return move in self.tabu_list

    def run(self, initial_tour: Optional[List[int]] = None) -> Tuple[List[int], float, list]:
        """Run Tabu Search.

        Returns:
            best_tour, best_length, history (list of best lengths over iterations)
        """
        # Initial solution
        if initial_tour is None:
            current_tour = random_tour(self.n, self.rng)
        else:
            current_tour = initial_tour[:]

        current_length = tour_length(current_tour, self.dist_matrix)
        best_tour = current_tour[:]
        best_length = current_length

        history = [best_length]
        no_improve = 0

        for iteration in range(self.max_iterations):
            neighbours = generate_neighbours(current_tour, self.neighbourhood_size)

            best_candidate = None
            best_candidate_length = float("inf")
            best_move = None

            for cand_tour, move in neighbours:
                cand_length = tour_length(cand_tour, self.dist_matrix)

                # Aspiration criterion: allow tabu move if it improves the global best
                is_tabu_move = self.is_tabu(move)
                if is_tabu_move and cand_length >= best_length:
                    continue  # skip this tabu move

                if cand_length < best_candidate_length:
                    best_candidate = cand_tour
                    best_candidate_length = cand_length
                    best_move = move

            if best_candidate is None:
                # No valid move found – could break or perturb
                break

            # Move to the best candidate
            current_tour = best_candidate
            current_length = best_candidate_length

            # Update tabu list
            if best_move is not None:
                self.tabu_list.append(best_move)

            # Update global best
            if current_length < best_length:
                best_tour = current_tour[:]
                best_length = current_length
                no_improve = 0
            else:
                no_improve += 1

            history.append(best_length)

            if no_improve >= self.max_no_improve:
                break

        return best_tour, best_length, history


# ---------------------------------------------------------------------------
# Example usage (you can move this into a notebook)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from tsp_utils import load_cities, compute_distance_matrix

    df = load_cities("data/cities.csv")
    dist = compute_distance_matrix(df)

    ts = TabuSearchTSP(
        dist_matrix=dist,
        tabu_tenure=15,
        max_iterations=500,
        max_no_improve=100,
        neighbourhood_size=80,
        seed=42,
    )

    best_tour, best_len, hist = ts.run()
    print(f"Best length found: {best_len:.2f}")
    print(f"Iterations recorded: {len(hist)}")
