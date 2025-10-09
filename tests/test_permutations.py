import numpy as np
from cautils.permutations import (
    get_nuclei_boundary,
    get_nuclei_sum_marker,
    subset_resdmat,
    get_combinations,
    meshgrid_like,
    get_combinations_lx_filter,
    calculate_single_distance_marker_sums,
    calculate_all_distance_marker_sums,
    normalize_marker,
    get_max_shrinkage,
    get_boundary_permutation_marker,
)


class TestPermutations:
    def setup_method(self):
        self.resdmat = np.random.rand(11, 8, 15)
        self.resdmat[-2, :, :] = 0
        self.resdmat[-2, :, 0] = np.array([1, 0, 1, 0, 1, 0, 1, 0])
        self.resdmat[-2, :, 1] = 1
        self.resdmat[-2, :, 2] = 1
        self.resdmat[-2, :, 3] = np.array([0, 1, 1, 0, 0, 0, 0, 0])
        self.inner = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        self.outer = np.array([3, 4, 4, 3, 3, 3, 3, 3])
        self.max_boundary = np.array([6, 7, 7, 6, 6, 6, 6, 6])
        self.indexes = list(range(8))
        self.combs_arr = get_combinations(self.indexes, return_array=True)
        self.dmax = 3
        self.allowed_combinations = get_combinations_lx_filter(
            self.combs_arr, self.dmax
        )

    def test_get_nuclei_boundary(self):
        inner, outer, max_boundary = get_nuclei_boundary(self.resdmat)
        assert inner.shape == (8,)
        assert outer.shape == (8,)
        assert max_boundary.shape == (8,)
        assert np.all(inner <= outer)
        assert np.all(outer <= max_boundary)
        assert np.all(inner == self.inner)
        assert np.all(outer == self.outer)
        assert np.all(max_boundary == self.max_boundary)

    def test_get_nuclei_sum_marker(self):
        inner, outer, _ = get_nuclei_boundary(self.resdmat)
        marker = get_nuclei_sum_marker(self.resdmat, inner, outer)
        assert marker.shape == (self.resdmat.shape[0] + 1,)

    def test_subset_resdmat(self):
        inner, outer, max_boundary = get_nuclei_boundary(self.resdmat)
        subset = subset_resdmat(self.resdmat, outer, max_boundary)
        assert subset.shape == (self.resdmat.shape[0], self.resdmat.shape[1], self.dmax)

    def test_get_combinations(self):
        combs = get_combinations(self.indexes)
        assert len(combs) == 256

    def test_meshgrid_like(self):
        grid = meshgrid_like(3, 2)
        assert grid.shape == (9, 2)

    def test_get_combinations_lx_filter(self):
        filtered_combs = get_combinations_lx_filter(self.combs_arr, self.dmax)
        assert filtered_combs.shape[0] > 0
        assert filtered_combs.shape[1] == self.dmax
        if self.dmax == 3 and len(self.indexes) == 8:
            assert filtered_combs.shape[0] == 320

    def test_calculate_single_distance_marker_sums(self):
        inner, outer, max_boundary = get_nuclei_boundary(self.resdmat)
        subset = subset_resdmat(self.resdmat, outer, max_boundary)
        marker_sums = calculate_single_distance_marker_sums(subset, self.combs_arr)
        assert marker_sums.shape == (256, 3, 12)

    def test_calculate_all_distance_marker_sums(self):
        inner, outer, max_boundary = get_nuclei_boundary(self.resdmat)
        subset = subset_resdmat(self.resdmat, outer, max_boundary)
        marker_sums = calculate_single_distance_marker_sums(subset, self.combs_arr)
        all_marker_sums = calculate_all_distance_marker_sums(
            subset, self.allowed_combinations, marker_sums
        )
        assert all_marker_sums.shape[0] > 0

    def test_normalize_marker(self):
        inner, outer, max_boundary = get_nuclei_boundary(self.resdmat)
        subset = subset_resdmat(self.resdmat, outer, max_boundary)
        marker_sums = calculate_single_distance_marker_sums(subset, self.combs_arr)
        all_marker_sums = calculate_all_distance_marker_sums(
            subset, self.allowed_combinations, marker_sums
        )
        nuclei_marker = get_nuclei_sum_marker(self.resdmat, inner, outer)
        normalized = normalize_marker(all_marker_sums, nuclei_marker)
        assert normalized.shape[0] > 0

    def test_get_max_shrinkage(self):
        shrinkage = get_max_shrinkage(self.resdmat)
        assert shrinkage >= 0

    def test_get_boundary_permutation_marker(self):
        marker = get_boundary_permutation_marker(
            self.resdmat, self.combs_arr, self.allowed_combinations
        )
        assert marker.shape[0] > 0
