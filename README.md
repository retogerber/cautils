# cautils

cautils (cell type annotation utils) is an utility library for cell intensity signal aggregation in imaging mass cytometry.

## Installation

Install directly from GitHub using pip (python >= 3.12):

```bash
pip install git+https://github.com/retogerber/cautils.git
```

## Examples

### Getis-Ord 

Functionality to calculate the Getis-Ord G statistic [^1] on a regular grid (image).

```python
import cautils.gettisord as cg
import numpy as np

image = np.random.randint(0,100,(100,100))

# get GZ normalization for radius of 1.0 (Rook neighborhood)
GZ, _ = cg.G(image, radius=1.0)

# get GZ normalization for radius of 1.5 (Queen neighborhood)
GZ, _ = cg.G(image, radius=1.5)

# also get p-values of hot spots
GZ, GP = cg.G(image, radius=1.5, GPtype=cg.GPVAL_TYPE_HOT)
# of cold spots
GZ, GP = cg.G(image, radius=1.5, GPtype=cg.GPVAL_TYPE_COLD)
# both
GZ, GP = cg.G(image, radius=1.5, GPtype=cg.GPVAL_TYPE_HOT + cg.GPVAL_TYPE_COLD)

# explicit kernel
kernel = Kernel(1.5, include_center=True, weight=KERNEL_WEIGHT_NONE, normalize=True)
kernel.kernel
GZ, _ = cg.G(image, kernel = kernel)
```

### Random masks 

Resamples cell segmentation masks by applying random affine transformations to single cells (similar as described here: [^2]).

```python
import cautils.random_mask as cr
import numpy as np
import cv2

# create example image and mask
image = np.random.randint(0,100,(1,100,100))
mask = np.zeros((100,100), dtype=np.uint8)
xycoords = np.random.randint(0,100,(200,2))
mask[xycoords[:,0], xycoords[:,1]] = np.arange(1,201)
mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((3,3), dtype=np.uint8), iterations=3)
channel_names = ['channel_1']

# define sampling options
affine_options={
    "sampling_distribution": "uniform",
    "scale_lower": 0.8,
    "scale_upper": 1.2,
    "translation_lower": -1.0,
    "translation_upper": 1.0,
    "shear_lower": -0.1,
    "shear_upper": 0.1,
    "rotation_lower": -15/180*np.pi,
    "rotation_upper": 15/180*np.pi,
    }
# create random masks
random_masks = get_random_masks(
    mask, 
    n_iter=2, # number of iterations
    pad=None, # padding used in each individual transformation, None means automatic
    affine_options=affine_options
    )
# or directly get median intensities of sampled masks
df = cr.affine_medians(image, mask, channel_names, n_iter=10, pad=None, affine_options=affine_options)
```


### Various features

Function to calculate various features, potentially useful for cell type annotation.

```python
import cautils.score as cs
df = cs.calculate_features(image, mask)
```

### Radial intensities

Calculate an alternative representation for each cell in terms of distance from centroid and angle, compared to x and y coordinates.

```python
import cautils.cell as cc
sa = cc.Sample(image, mask, mask, channel_names)

# calculate mean intensities per cell
sa.calculate_cell_intensities()
sa.intensity.intensities

# compute radial representation
# scale: upsampling during calculation, scale=1 is no upsampling
# nangles: number of angles, should be multiple of 2
# rmax: maximum distance of radial representation
sa.calculate_radial_intensities(scale=2, nangles=8, rmax=12)
sa.radial_intensity.intensities


# the radial representation allows for efficient sampling of cell mask
# dmax: maximum number of pixels to expand
sa.prepare_permutation(dmax=2)

cellid = 1
# apply permutation for single cell, expand outward
permutation_result_cellid = sa.calculate_permutation(cellid,channel_names[0], only_incell=False)
# apply permutation for single cell, offset inside, expand outward
permutation_result_cellid = sa.calculate_permutation(cellid,channel_names[0], only_incell=False, offset=-2)
# apply permutation for single cell, offset inside, expand outward, restrict to in cell only
permutation_result_cellid = sa.calculate_permutation(cellid,channel_names[0], only_incell=True, offset=-2)

# for all cells
permutation_result = sa.calculate_permutations(channel_names[0], only_incell=False)
```




[^1]: https://doi.org/10.1111/j.1538-4632.1992.tb00261.x
[^2]: https://doi.org/10.1371/journal.pcbi.1013350