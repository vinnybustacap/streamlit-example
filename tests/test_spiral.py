"""Unit tests for the spiral module."""

import numpy as np
import pandas as pd
import pytest

from spiral import compute_spiral_coordinates, create_spiral_dataframe


class TestComputeSpiralCoordinates:
    """Tests for compute_spiral_coordinates."""

    def test_returns_correct_length(self):
        x, y = compute_spiral_coordinates(100, 5)
        assert len(x) == 100
        assert len(y) == 100

    def test_single_point(self):
        x, y = compute_spiral_coordinates(1, 1)
        assert len(x) == 1
        assert len(y) == 1

    def test_start_at_origin(self):
        x, y = compute_spiral_coordinates(50, 3)
        assert x[0] == pytest.approx(0.0, abs=1e-10)
        assert y[0] == pytest.approx(0.0, abs=1e-10)

    def test_end_point_on_unit_circle(self):
        x, y = compute_spiral_coordinates(100, 1)
        # Last point: radius=1, theta=2*pi => cos(2*pi)=1, sin(2*pi)=0
        assert x[-1] == pytest.approx(1.0, abs=1e-10)
        assert y[-1] == pytest.approx(0.0, abs=1e-10)

    def test_radius_increases_linearly(self):
        num_points = 50
        x, y = compute_spiral_coordinates(num_points, 3)
        radii = np.sqrt(x**2 + y**2)
        expected_radii = np.linspace(0, 1, num_points)
        np.testing.assert_allclose(radii, expected_radii, atol=1e-10)

    def test_more_turns_increases_angular_coverage(self):
        x1, y1 = compute_spiral_coordinates(1000, 1)
        x2, y2 = compute_spiral_coordinates(1000, 5)
        # Both spirals should have the same radii but different angles
        radii1 = np.sqrt(x1**2 + y1**2)
        radii2 = np.sqrt(x2**2 + y2**2)
        np.testing.assert_allclose(radii1, radii2, atol=1e-10)

    def test_returns_numpy_arrays(self):
        x, y = compute_spiral_coordinates(10, 2)
        assert isinstance(x, np.ndarray)
        assert isinstance(y, np.ndarray)

    def test_coordinates_bounded(self):
        x, y = compute_spiral_coordinates(500, 10)
        # Radius is at most 1, so |x| <= 1 and |y| <= 1
        assert np.all(np.abs(x) <= 1.0 + 1e-10)
        assert np.all(np.abs(y) <= 1.0 + 1e-10)

    def test_invalid_num_points_raises(self):
        with pytest.raises(ValueError, match="num_points must be at least 1"):
            compute_spiral_coordinates(0, 5)

    def test_invalid_num_turns_raises(self):
        with pytest.raises(ValueError, match="num_turns must be at least 1"):
            compute_spiral_coordinates(10, 0)

    def test_negative_num_points_raises(self):
        with pytest.raises(ValueError, match="num_points must be at least 1"):
            compute_spiral_coordinates(-5, 3)

    def test_negative_num_turns_raises(self):
        with pytest.raises(ValueError, match="num_turns must be at least 1"):
            compute_spiral_coordinates(10, -2)

    def test_large_number_of_points(self):
        x, y = compute_spiral_coordinates(10000, 31)
        assert len(x) == 10000
        assert len(y) == 10000


class TestCreateSpiralDataframe:
    """Tests for create_spiral_dataframe."""

    def test_returns_dataframe(self):
        df = create_spiral_dataframe(100, 5)
        assert isinstance(df, pd.DataFrame)

    def test_has_expected_columns(self):
        df = create_spiral_dataframe(50, 3)
        assert list(df.columns) == ["x", "y", "idx", "rand"]

    def test_correct_row_count(self):
        df = create_spiral_dataframe(200, 10)
        assert len(df) == 200

    def test_idx_column_ranges_zero_to_one(self):
        df = create_spiral_dataframe(100, 5)
        assert df["idx"].iloc[0] == pytest.approx(0.0)
        assert df["idx"].iloc[-1] == pytest.approx(1.0)

    def test_idx_column_monotonically_increasing(self):
        df = create_spiral_dataframe(100, 5)
        assert df["idx"].is_monotonic_increasing

    def test_x_y_match_compute_spiral(self):
        np.random.seed(42)
        df = create_spiral_dataframe(50, 3)
        x, y = compute_spiral_coordinates(50, 3)
        np.testing.assert_allclose(df["x"].values, x, atol=1e-10)
        np.testing.assert_allclose(df["y"].values, y, atol=1e-10)

    def test_rand_column_is_random(self):
        df = create_spiral_dataframe(1000, 5)
        # rand should have mean ~0 and std ~1 for large samples
        assert abs(df["rand"].mean()) < 0.2
        assert abs(df["rand"].std() - 1.0) < 0.2

    def test_single_point_dataframe(self):
        df = create_spiral_dataframe(1, 1)
        assert len(df) == 1
        assert df["x"].iloc[0] == pytest.approx(0.0, abs=1e-10)
        assert df["y"].iloc[0] == pytest.approx(0.0, abs=1e-10)

    def test_dtypes_are_numeric(self):
        df = create_spiral_dataframe(50, 3)
        assert pd.api.types.is_float_dtype(df["x"])
        assert pd.api.types.is_float_dtype(df["y"])
        assert pd.api.types.is_float_dtype(df["idx"])
        assert pd.api.types.is_float_dtype(df["rand"])

    def test_invalid_params_propagate_error(self):
        with pytest.raises(ValueError):
            create_spiral_dataframe(0, 5)
        with pytest.raises(ValueError):
            create_spiral_dataframe(10, 0)
