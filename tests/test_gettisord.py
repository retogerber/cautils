"""Unit tests for cautils.gettisord module functions and classes.

Mostly auto generated tests.
"""

import numpy as np
import pytest
from cautils import gettisord as gt
import scipy.stats


# Python
class TestGettisord:
    def test_get_circular_kernel_behavior(self):
        # distance=1.0 -> diameter = 3
        k = gt.get_circular_kernel(
            1.0, include_center=True, weight=gt.KERNEL_WEIGHT_NONE
        )
        assert k.shape == (3, 3)
        # expected: center and orthogonal neighbors set (diagonals are >1.0)
        expected = np.array(
            [[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        assert np.array_equal(k, expected)
        # include_center=False clears center
        k_nocenter = gt.get_circular_kernel(
            1.0, include_center=False, weight=gt.KERNEL_WEIGHT_NONE
        )
        expected_nocenter = expected.copy()
        expected_nocenter[1, 1] = 0.0
        assert np.array_equal(k_nocenter, expected_nocenter)

    def test_Kernel(self):
        ker = gt.Kernel(
            1.0, include_center=False, weight=gt.KERNEL_WEIGHT_NONE, normalize=False
        )
        assert ker.diameter == 3
        test_kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float64)
        assert np.all(ker.kernel == test_kernel)
        assert ker.w == 4.0
        test_offsets = np.array([[0, 1], [1, 0], [1, 2], [2, 1]])
        assert np.all(ker.offsets == test_offsets)
        assert np.all(ker.kernel_flat == 1.0)

    def test_man_pad_edge_and_constant(self):
        arr = np.array([[1, 2], [3, 4]], dtype=np.int32)
        pm_edge = gt.man_pad(arr, distance=1, pad_type="edge")
        # padded shape
        assert pm_edge.shape == (4, 4)
        # center region equals original
        assert np.array_equal(pm_edge[1:-1, 1:-1], arr)
        # check replicated edges
        assert pm_edge[0, 1] == arr[0, 0]  # top row replicated from first row
        assert pm_edge[-1, 2] == arr[-1, -1]  # bottom row replicated
        # constant padding with non-zero pad_value should set borders to pad_value
        pm_const = gt.man_pad(arr, distance=1, pad_type="constant", pad_value=7)
        assert pm_const.shape == (4, 4)
        assert np.array_equal(pm_const[1:-1, 1:-1], arr)
        # edges and corners should be pad_value
        assert pm_const[0, 0] == 7
        assert pm_const[0, 1] == 7
        assert pm_const[-1, -1] == 7

    def test_split_GPtype_values(self):
        # GPVAL_TYPE_BOTH only
        res_both = gt.split_GPtype(gt.GPVAL_TYPE_BOTH)
        assert np.array_equal(res_both, np.array([1, 0, 0], dtype=np.uint8))
        # hot + cold (1 + 2 = 3)
        res_hot_cold = gt.split_GPtype(gt.GPVAL_TYPE_HOT + gt.GPVAL_TYPE_COLD)
        assert np.array_equal(res_hot_cold, np.array([0, 1, 1], dtype=np.uint8))
        # hot only
        res_hot = gt.split_GPtype(gt.GPVAL_TYPE_HOT)
        assert np.array_equal(res_hot, np.array([0, 0, 1], dtype=np.uint8))

    def test_G_classical_center_zero(self):
        # 3x3 with elevated center
        x = np.ones((5, 5), dtype=np.float64)
        x[2, 2] = 2.0
        Gout = gt.G_classical(x, normalize=True)
        # shape preserved
        assert Gout.shape == x.shape
        # symmetry implies center should be approximately zero (as computed analytically)
        assert Gout[2, 2] == pytest.approx(4 / 3, abs=1e-12)
        # other entries finite
        assert np.isfinite(Gout).all()

    def test_G_permutation_fast_small(self):
        # small deterministic array
        x = np.ones((5, 5), dtype=np.float64)
        x[2, 2] = 2.0
        Gi, GPi = gt.G_permutation_fast(
            x,
            connectivity=gt.CONNECTIVITY_QUEEN,
            n_iter=99,
            seed=42,
            GPtype=gt.GPVAL_TYPE_BOTH,
            Gstar=True,
        )
        # shapes
        assert Gi.shape == x.shape
        # For GPVAL_TYPE_BOTH (value 4) split_GPtype yields a single returned p-value layer here
        assert GPi[0, :, :].shape == Gi.shape
        # Gi finite and GPi in [0,1]
        assert np.isfinite(Gi).all()
        assert np.all(GPi >= 0.0) and np.all(GPi <= 1.0)

    def test_G_classical_matches_G_classical_function(self):
        x = np.ones((5, 5), dtype=np.float64)
        x[2, 2] = 10.0
        Gout, GPout = gt.G(
            x,
            n_iter=0,
            radius=None,
            kernel=gt.Kernel(
                1.5, include_center=True, weight=gt.KERNEL_WEIGHT_NONE, normalize=False
            ),
            GPtype=gt.GPVAL_TYPE_BOTH,
        )
        Gclass = gt.G_classical(
            x,
            kernel=gt.Kernel(
                1.5, include_center=True, weight=gt.KERNEL_WEIGHT_NONE, normalize=False
            ),
            normalize=True,
        )
        # shapes
        assert Gout.shape == Gclass.shape == x.shape
        # values equal to analytic classical
        assert np.allclose(Gout, Gclass, atol=1e-12)
        # check p-value computation
        GPtmp = (1.0 - scipy.stats.norm.cdf(np.abs(Gclass))) * 2
        assert GPout.shape[1:] == x.shape
        assert np.allclose(GPout[0], GPtmp, atol=1e-12)
        assert np.isfinite(Gout).all()
        assert np.all(GPout >= 0.0) and np.all(GPout <= 1.0)

    def test_G_with_radius_uses_G_classical_radius(self):
        radius = 3
        x = np.random.RandomState(0).rand(7, 7).astype(np.float64)
        G_radius, GP_radius = gt.G(
            x,
            n_iter=0,
            radius=radius,
            kernel=gt.Kernel(
                1.5, include_center=True, weight=gt.KERNEL_WEIGHT_NONE, normalize=False
            ),
        )
        # compute expected via G_classical_radius
        kernel_small = gt.Kernel(
            1.5, include_center=True, weight=gt.KERNEL_WEIGHT_NONE, normalize=False
        )
        kernel2 = gt.Kernel(
            radius, include_center=True, weight=gt.KERNEL_WEIGHT_NONE, normalize=False
        )
        G_expected = gt.G_classical_radius(
            x, kernel=kernel_small, kernel2=kernel2, normalize=True
        )
        assert G_radius.shape == x.shape
        assert np.allclose(G_radius, G_expected, atol=1e-12)
        # GP produced and in range
        assert GP_radius.shape[1:] == x.shape
        assert np.all(GP_radius >= 0.0) and np.all(GP_radius <= 1.0)

    def test_G_integer_input_casting_and_return_shapes(self):
        # small integer array with modest values so casting will be attempted but safe
        x_int = (np.arange(16, dtype=np.int32).reshape(4, 4) % 5).astype(np.int32)
        Gout, GPout = gt.G(x_int, n_iter=0)
        assert Gout.shape == x_int.shape
        assert GPout.shape[1:] == x_int.shape
        assert np.isfinite(Gout).all()
        assert np.all(GPout >= 0.0) and np.all(GPout <= 1.0)

    def test_G_invalid_aggregation_raises(self):
        x = np.ones((4, 4), dtype=np.float64)

        with pytest.raises(AssertionError):
            gt.G(x, n_iter=0, aggregation="sum")

    def test_G_permutation_fast_GP_range_and_shapes(self):
        # deterministic small array
        x = np.ones((5, 5), dtype=np.float64)
        x[2, 2] = 2.0
        # use a small number of iterations to keep test fast
        Gi, GPi = gt.G(
            x,
            n_iter=7,
            radius=None,
            kernel=gt.Kernel(
                1.5, include_center=True, weight=gt.KERNEL_WEIGHT_NONE, normalize=False
            ),
            fast=True,
            GPtype=gt.GPVAL_TYPE_BOTH,
            seed=123,
        )
        assert Gi.shape == x.shape
        # GP first axis equals number of requested tests (split_GPtype)
        which = gt.split_GPtype(gt.GPVAL_TYPE_BOTH)
        assert GPi.shape[0] == np.sum(which)
        assert GPi.shape[1:] == x.shape
        assert np.isfinite(Gi).all()
        assert np.all(GPi >= 0.0) and np.all(GPi <= 1.0)
