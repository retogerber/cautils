import pytest
import numpy as np
import polars as pl
from cautils.intensities import get_cell_intensities

# FILE: src/cautils/test_intensities.py


class TestIntensities:
    def test_get_cell_intensities_mean(self):
        img = np.random.rand(3, 10, 10)
        mask = np.random.randint(0, 2, (10, 10))
        names = ["channel1", "channel2", "channel3"]
        df = get_cell_intensities(img, mask, names, aggr_type="mean")
        assert isinstance(df, pl.DataFrame)
        assert set(df.columns) == set(names + ["ObjectNumber", "area", "x", "y"])

    def test_get_cell_intensities_max(self):
        img = np.random.rand(3, 10, 10)
        mask = np.random.randint(0, 2, (10, 10))
        names = ["channel1", "channel2", "channel3"]
        df = get_cell_intensities(img, mask, names, aggr_type="max")
        assert isinstance(df, pl.DataFrame)
        assert set(df.columns) == set(names + ["ObjectNumber", "area", "x", "y"])

    def test_get_cell_intensities_std(self):
        img = np.random.rand(3, 10, 10)
        mask = np.random.randint(0, 2, (10, 10))
        names = ["channel1", "channel2", "channel3"]
        df = get_cell_intensities(img, mask, names, aggr_type="std")
        assert isinstance(df, pl.DataFrame)
        assert set(df.columns) == set(names + ["ObjectNumber", "area", "x", "y"])

    def test_get_cell_intensities_invalid_type(self):
        img = np.random.rand(3, 10, 10)
        mask = np.random.randint(0, 2, (10, 10))
        names = ["channel1", "channel2", "channel3"]
        with pytest.raises(ValueError):
            get_cell_intensities(img, mask, names, aggr_type="invalid")

    def test_get_cell_intensities_single_channel(self):
        img = np.random.rand(1, 10, 10)
        mask = np.random.randint(0, 2, (10, 10))
        names = ["channel1"]
        df = get_cell_intensities(img, mask, names, aggr_type="mean")
        assert isinstance(df, pl.DataFrame)
        assert set(df.columns) == set([names[0], "ObjectNumber", "area", "x", "y"])
