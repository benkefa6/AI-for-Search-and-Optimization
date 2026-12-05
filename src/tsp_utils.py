"""
TSP utilities for the AIOD assessment (UWE UFCE11-15-M).

Provides data loading, Euclidean distance calculation, tour representation,
and objective function for the Traveling Salesman Problem.
Students should extend this with their chosen search algorithms.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple


def load_cities(filepath: str = "data/cities.csv") -> pd.DataFrame:
    """Load city coordinates from CSV.

    Args:
        filepath: Path to cities.csv (columns: City, X, Y).

    Returns:
        DataFrame with City, X, Y columns.
    """
    df = pd.read_csv(filepath)
    if not {"City", "X", "Y"}.issubset(df.columns):
        raise ValueError("CSV must contain columns: City, X, Y")
    return df


def compute_distance_matrix(df: pd.DataFrame) -> np.ndarray:
    """Compute Euclidean distance matrix between all pairs of cities.

    Args:
        df: DataFrame with X, Y columns.

    Returns:
        Symmetric n x n distance matrix.
    """
    coords = df[["X", "Y"]].to_numpy()
    # Efficient pairwise Euclidean distances
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))
    return dist


def tour_length(tour: List[int], dist_matrix: np.ndarray) -> float:
    """Calculate total length of a tour (permutation of city indices).

    The tour returns to the starting city.

    Args:
        tour: List of city indices (0-based), length n, each city once.
        dist_matrix: Precomputed distance matrix.

    Returns:
        Total Euclidean distance of the closed tour.
    """
    if len(tour) != dist_matrix.shape[0]:
        raise ValueError("Tour length must equal number of cities")
    if len(set(tour)) != len(tour):
        raise ValueError("Tour must visit each city exactly once")

    total = 0.0
    n = len(tour)
    for i in range(n):
        total += dist_matrix[tour[i], tour[(i + 1) % n]]
    return total


def random_tour(n: int, rng: np.random.Generator = None) -> List[int]:
    """Generate a random permutation of city indices.

    Args:
        n: Number of cities.
        rng: NumPy random generator (for reproducibility).

    Returns:
        List of indices [0..n-1] in random order.
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.permutation(n).tolist()


def subset_cities(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Create a smaller instance by taking the first n cities (or a seeded sample).

    Useful for scalability experiments (10, 20, 30, 40, 50 cities).

    Args:
        df: Full cities DataFrame.
        n: Desired number of cities.
        seed: Random seed if sampling.

    Returns:
        DataFrame with n cities.
    """
    if n > len(df):
        raise ValueError(f"Requested {n} cities but only {len(df)} available")
    # Deterministic: take first n after a fixed shuffle for reproducibility
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(df))[:n]
    return df.iloc[sorted(indices)].reset_index(drop=True)


if __name__ == "__main__":
    # Quick smoke test
    df = load_cities("data/cities.csv")
    print(f"Loaded {len(df)} cities")
    dist = compute_distance_matrix(df)
    print(f"Distance matrix shape: {dist.shape}")
    tour = random_tour(len(df))
    length = tour_length(tour, dist)
    print(f"Random tour length: {length:.2f}")
