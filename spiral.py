"""Spiral data generation utilities."""

import numpy as np
import pandas as pd


def compute_spiral_coordinates(num_points: int, num_turns: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute x, y coordinates for a spiral with the given parameters.

    Args:
        num_points: Number of points in the spiral.
        num_turns: Number of turns in the spiral.

    Returns:
        Tuple of (x, y) coordinate arrays.

    Raises:
        ValueError: If num_points < 1 or num_turns < 1.
    """
    if num_points < 1:
        raise ValueError("num_points must be at least 1")
    if num_turns < 1:
        raise ValueError("num_turns must be at least 1")

    indices = np.linspace(0, 1, num_points)
    theta = 2 * np.pi * num_turns * indices
    radius = indices

    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    return x, y


def create_spiral_dataframe(num_points: int, num_turns: int) -> pd.DataFrame:
    """Create a DataFrame with spiral coordinates and metadata columns.

    Args:
        num_points: Number of points in the spiral.
        num_turns: Number of turns in the spiral.

    Returns:
        DataFrame with columns: x, y, idx, rand.
    """
    x, y = compute_spiral_coordinates(num_points, num_turns)
    indices = np.linspace(0, 1, num_points)

    df = pd.DataFrame({
        "x": x,
        "y": y,
        "idx": indices,
        "rand": np.random.randn(num_points),
    })
    return df
