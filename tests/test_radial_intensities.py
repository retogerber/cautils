import pytest
import numpy as np
from cautils.radial_intensities import (
    to_euclid_coords,
    get_kernel_from_output,
    side,
    circle,
    in_approx_cone,
    create_kernel,
    create_kernel_list,
    create_kernel_diff_list,
    create_bbox,
    get_subimg_part,
    scale_subimg,
    bbox_centroids,
    calculate_radial_intensities,
    nuclei_only_radial_intensities,
    cytoplasma_only_radial_intensities,
    nocell_radial_intensities,
    interp_weight,
    resize_1d,
    scale_cell_boundary,
    scale_cell_boundary_all,
)
from numba.typed import List

# FILE: tests/test_radial_intensities.py


class TestRadialIntensities:
    def test_side(self):
        result = side(0.0, 0.0, 1.0, 1.0, 0.5, 0.5)
        assert result == 0.0

    def test_circle(self):
        result = circle(np.pi / 2)
        assert np.allclose(result, [0.0, 1.0])

    def test_in_approx_cone(self):
        pt = np.array([0.5, 0.5])
        r = 1.0
        phi = np.pi / 4
        epsphi = np.pi / 8
        result = in_approx_cone(pt, r, phi, epsphi)
        assert result

    def test_to_euclid_coords(self):
        inmat = np.random.rand(2, 3, 4, 5)
        tidn = get_kernel_from_output(inmat)
        result = to_euclid_coords(0, inmat, tidn)
        assert result.shape == (3, tidn.shape[0], tidn.shape[1])

    def test_to_euclid_coords_no_tidn(self):
        inmat = np.random.rand(2, 3, 4, 5)
        result = to_euclid_coords(0, inmat)
        assert result.shape == (3, 11, 11)  # Default tidn shape when scale=1

    def test_to_euclid_coords_scale(self):
        inmat = np.random.rand(2, 3, 4, 5)
        tidn = get_kernel_from_output(inmat, scale=2)
        result = to_euclid_coords(0, inmat, tidn, scale=2)
        assert result.shape == (3, tidn.shape[0], tidn.shape[1])

    def test_to_euclid_coords_invalid_index(self):
        inmat = np.random.rand(2, 3, 4, 5)
        tidn = get_kernel_from_output(inmat)
        with pytest.raises(IndexError):
            to_euclid_coords(10, inmat, tidn)  # Index out of range

    def test_to_euclid_coords_empty_input(self):
        inmat = np.zeros((2, 3, 4, 5))
        tidn = get_kernel_from_output(inmat)
        result = to_euclid_coords(0, inmat, tidn)
        assert np.all(result == 0)

    def test_to_euclid_coords_different_shapes(self):
        inmat = np.random.rand(2, 3, 6, 7)
        tidn = get_kernel_from_output(inmat)
        result = to_euclid_coords(0, inmat, tidn)
        assert result.shape == (3, tidn.shape[0], tidn.shape[1])

    def test_create_kernel(self):
        tis = (21, 21)
        r = 10.0
        phi = np.pi / 4
        epsphi = np.pi / 8
        result = create_kernel(tis, r, phi, epsphi)
        assert result.shape == tis
        assert result.dtype == np.bool_

    def test_create_kernel_list(self):
        tis = (21, 21)
        rs = np.linspace(1, 10, 10)
        phis = np.linspace(0, 2 * np.pi, 8)
        epsphi = np.pi / 8
        result = create_kernel_list(tis, rs, phis, epsphi)
        assert len(result) == len(rs) * len(phis)
        assert result[0].shape == tis

    def test_create_kernel_diff_list(self):
        tis = (21, 21)
        rs = np.linspace(1, 10, 10)
        phis = np.linspace(0, 2 * np.pi, 8)
        epsphi = np.pi / 8
        tils = create_kernel_list(tis, rs, phis, epsphi)
        result = create_kernel_diff_list(tils)
        assert len(result) == len(tils)
        assert result[0].shape == tis

    def test_create_bbox(self):
        p0 = np.array([10, 10])
        sh = (21, 21)
        imgsh = (1, 100, 100)
        img_bbox, kernel_bbox = create_bbox(p0, sh, imgsh)
        assert len(img_bbox) == 4
        assert len(kernel_bbox) == 4

    def test_get_subimg_part(self):
        image = np.random.rand(3, 100, 100)
        mask = np.random.randint(0, 2, (3, 100, 100))
        mask_nuc = np.random.randint(0, 2, (3, 100, 100))
        cellid = 1
        cellbbox = List([10, 10, 20, 20])
        cellcentroid = np.array([15, 15])
        result, p0 = get_subimg_part(
            image, mask, mask_nuc, cellid, cellbbox, cellcentroid
        )
        assert result.shape[1:] == (30, 30)
        assert p0.shape == (2,)

    def test_scale_subimg(self):
        subimg = np.random.rand(10, 20, 20)
        p0 = np.array([10, 10])
        scale = 2
        result, p0_scaled = scale_subimg(subimg, p0, scale=scale)
        assert result.shape == (10, 40, 40)
        assert np.all(p0_scaled == p0 * scale)

    def test_bbox_centroids(self):
        mask = np.random.randint(0, 5, (100, 100))
        centroids, bboxs = bbox_centroids(mask)
        assert centroids.shape[1] == 2
        assert bboxs.shape[1] == 4

    def test_calculate_radial_intensities(self):
        subimg = np.random.rand(10, 21, 21)
        tidn = np.random.randint(0, 10, (21, 21))
        rs = np.linspace(1, 10, 10)
        phis = np.linspace(0, 2 * np.pi, 8)
        p0 = np.array([10, 10])
        resmat, resdmat = calculate_radial_intensities(subimg, tidn, rs, phis, p0)
        assert resmat.shape == (10, len(phis), len(rs))
        assert resdmat.shape == (10, len(phis), len(rs))

    def test_nuclei_only_radial_intensities(self):
        resdmat = np.random.rand(10, 8, 10)
        result = nuclei_only_radial_intensities(resdmat)
        assert result.shape == resdmat.shape

    def test_cytoplasma_only_radial_intensities(self):
        resdmat = np.random.rand(10, 8, 10)
        result = cytoplasma_only_radial_intensities(resdmat)
        assert result.shape == resdmat.shape

    def test_nocell_radial_intensities(self):
        resdmat = np.random.rand(10, 8, 10)
        result = nocell_radial_intensities(resdmat)
        assert result.shape == resdmat.shape

    def test_interp_weight(self):
        result = interp_weight(0.5)
        assert isinstance(result, float)

    def test_resize_1d(self):
        fp = np.random.rand(10)
        extent = 20
        result = resize_1d(fp, extent)
        assert result.shape == (extent,)

    def test_scale_cell_boundary(self):
        resdmatacelli = np.random.rand(10, 8, 10)
        extent = 20
        result = scale_cell_boundary(resdmatacelli, extent)
        assert result.shape == (10, 8, extent)

    def test_scale_cell_boundary_all(self):
        resdmata = np.random.rand(5, 10, 8, 10)
        extent = 20
        result = scale_cell_boundary_all(resdmata, extent)
        assert result.shape == (5, 10, 8, extent)
