import numpy as np
from cautils.utils import bbox_centroids

# FILE: tests/test_radial_intensities.py


class TestRadialIntensities:
    def test_bbox_centroids(self):
        mask = np.random.randint(0, 5, (100, 100))
        centroids, bboxs = bbox_centroids(mask)
        assert centroids.shape[1] == 2
        assert bboxs.shape[1] == 4
