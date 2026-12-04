import numpy as np

from depth_utils import estimate_object_depth


def test_returns_median_from_central_box_region():
    depth = np.full((20, 20), 2.0, dtype=np.float32)
    # bbox [2, 2, 18, 18] has a central 50% ROI of [6:14, 6:14].
    depth[6:14, 6:14] = 3.0

    value = estimate_object_depth(depth, [2, 2, 18, 18])

    assert value == 3.0


def test_returns_none_for_invalid_box():
    depth = np.ones((10, 10), dtype=np.float32)

    assert estimate_object_depth(depth, [8, 8, 2, 2]) is None


def test_ignores_nan_and_non_positive_values():
    depth = np.array(
        [[np.nan, 0.0], [4.0, 6.0]],
        dtype=np.float32,
    )

    value = estimate_object_depth(depth, [0, 0, 2, 2])

    assert value == 5.0


def test_returns_none_for_empty_or_invalid_depth_map():
    assert estimate_object_depth(None, [0, 0, 2, 2]) is None
    assert estimate_object_depth(np.array([]), [0, 0, 2, 2]) is None
