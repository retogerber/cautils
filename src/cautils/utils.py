import numpy as np
from numba import njit


@njit(cache=True)
def bbox_centroid_label_area(mask):
    maxval = int(np.max(mask) + 1)
    arealabels = np.zeros((maxval, 2), dtype=np.uint32)
    arealabels[:, 0] = np.arange(maxval)
    centroids = np.zeros((maxval, 3), dtype=float)
    bboxs = np.zeros((maxval, 4), dtype=np.int64)
    bboxs[:, 0] = np.max(np.array(mask.shape)) + 1
    bboxs[:, 1] = np.max(np.array(mask.shape)) + 1
    for i in range(mask.shape[0]):
        for j in range(mask.shape[1]):
            if mask[i, j] != 0:
                arealabels[mask[i, j], 1] += 1
                centroids[mask[i, j], :] += np.array([1, i, j])
                if i < bboxs[mask[i, j], 0]:
                    bboxs[mask[i, j], 0] = i
                if i + 1 > bboxs[mask[i, j], 2]:
                    bboxs[mask[i, j], 2] = i + 1
                if j < bboxs[mask[i, j], 1]:
                    bboxs[mask[i, j], 1] = j
                if j + 1 > bboxs[mask[i, j], 3]:
                    bboxs[mask[i, j], 3] = j + 1

    keep = centroids[:, 0] != 0
    arealabels = arealabels[keep, :]
    labels = arealabels[:, 0]
    areas = arealabels[:, 1]
    bboxs = bboxs[keep, :]
    centroids = centroids[keep, :]
    centroids[:, 1] /= centroids[:, 0]
    centroids[:, 2] /= centroids[:, 0]
    centroids = centroids[:, 1:]
    return bboxs, centroids, labels, areas


@njit(cache=True)
def bbox_centroids(mask):
    bbox, centroids, _, _ = bbox_centroid_label_area(mask)
    return centroids, bbox


@njit(cache=True)
def bbox_label(mask):
    bbox, _, labels, _ = bbox_centroid_label_area(mask)
    return labels, bbox


@njit(cache=True)
def bbox_centroid_label(mask):
    bbox, centroids, labels, _ = bbox_centroid_label_area(mask)
    return centroids, bbox, labels
