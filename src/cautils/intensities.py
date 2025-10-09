import numpy as np
import numpy.typing as npt
import scipy.ndimage
import polars as pl
from cautils.utils import bbox_centroid_label_area


def aggr_fn_from_str(s: str):
    if s == "mean":
        return scipy.ndimage.mean
    elif s == "max":
        return scipy.ndimage.maximum
    elif s == "min":
        return scipy.ndimage.minimum
    elif s == "std":
        return scipy.ndimage.standard_deviation
    else:
        raise ValueError("s must be one of 'mean', 'max', 'min', 'std'")


def get_cell_intensities(
    img: npt.ArrayLike,
    mask: npt.ArrayLike,
    names: list[str] = None,
    cellids: list[int] = None,
    aggr_type: str = "mean",
) -> pl.DataFrame:
    if img.ndim == 2:
        img = img[np.newaxis, :, :]
    assert img.shape[1:] == mask.shape
    assert img.ndim == 3
    if not (img.shape[0] == 1 and isinstance(names, str)):
        assert len(names) == img.shape[0]
    # get summaries
    _, xy, obs_cellids, areas = bbox_centroid_label_area(mask)

    # construct dataframe
    df = pl.DataFrame(
        {"ObjectNumber": obs_cellids, "area": areas, "x": xy[:, 0], "y": xy[:, 1]}
    )

    # add intensities
    if names is not None:
        fn = aggr_fn_from_str(aggr_type)
        mask_long = mask.ravel().astype(int)
        img_long = np.stack([img[i, :, :].ravel() for i in range(img.shape[0])])
        bin_long = ~(mask_long == 0)
        img_long = img_long[:, bin_long]
        mask_long = mask_long[bin_long]
        data = {
            name: fn(img_long[i, :], labels=mask_long, index=obs_cellids)
            for i, name in enumerate(names)
        }
        df = df.with_columns(**data)

    # filter to cellids if given and add missing cells
    if cellids is not None:
        # remove superfluous cells
        df = df.filter(pl.col("ObjectNumber").is_in(cellids))
        # add missing cells
        missing = set(cellids) - set(obs_cellids)
        if len(missing) > 0:
            dfls = []
            for m in missing:
                if names is not None:
                    tmpdf = pl.DataFrame(
                        {"ObjectNumber": [m], "area": [0], "x": [np.nan], "y": [np.nan]}
                    )
                else:
                    tmpdf = pl.DataFrame(
                        {
                            **{name: [0.0] for name in names},
                            "ObjectNumber": [m],
                            "area": [0],
                            "x": [np.nan],
                            "y": [np.nan],
                        }
                    )
                # ensure dtypes match
                for name in tmpdf.columns:
                    tmpdf = tmpdf.with_columns(pl.col(name).cast(df.schema[name]))
                dfls.append(tmpdf)
            df = pl.concat([df, *dfls], how="vertical")

        # sort by cellids
        df.sort(pl.col("ObjectNumber").sort_by(pl.Series(cellids)))
    return df
