"""マーカーを使わない測り方（ref_mm）と keep_edge の端の場合。

合成の画像（白い紙に黒い円）で、答えがわかっている状態から測る。
"""
import cv2
import numpy as np
import pytest

from count_and_measure import measure_image
from count_and_measure.measure import MarkerNotFoundError

PX_PER_MM = 8.0


def _paper(circles, size=(800, 1000)):
    """circles: [(x_px, y_px, 直径 mm)]"""
    img = np.full((*size, 3), 235, np.uint8)
    for x, y, d_mm in circles:
        cv2.circle(img, (x, y), int(round(d_mm * PX_PER_MM / 2)), (40, 40, 40), -1, cv2.LINE_AA)
    return img


CIRCLES = [(200, 200, 26.5), (500, 250, 20.0), (800, 500, 23.5)]


def test_ref_largest_scales_other_objects():
    r = measure_image(_paper(CIRCLES), ref_mm=26.5, ref="largest")
    assert r.count == 3
    assert r.marker_corners is None
    assert r.mm_per_px == pytest.approx(1 / PX_PER_MM, rel=0.02)
    assert sorted(o.length_mm for o in r.objects) == pytest.approx([20.0, 23.5, 26.5], rel=0.03)


def test_ref_smallest_uses_smallest_as_ruler():
    r = measure_image(_paper(CIRCLES), ref_mm=20.0, ref="smallest")
    assert r.mm_per_px == pytest.approx(1 / PX_PER_MM, rel=0.02)
    assert max(o.length_mm for o in r.objects) == pytest.approx(26.5, rel=0.03)


def test_ref_with_no_object_raises():
    blank = np.full((400, 400, 3), 235, np.uint8)
    with pytest.raises(MarkerNotFoundError):
        measure_image(blank, ref_mm=20.0)


def test_object_touching_edge_is_skipped_unless_keep_edge():
    circles = CIRCLES + [(5, 700, 23.5)]  # 画像の左の縁にかかる円
    img = _paper(circles)
    assert measure_image(img, ref_mm=26.5).count == 3
    assert measure_image(img, ref_mm=26.5, keep_edge=True).count == 4


def test_objects_are_numbered_in_reading_order():
    r = measure_image(_paper(CIRCLES), ref_mm=26.5)
    assert [o.index for o in r.objects] == [1, 2, 3]
    xs = [o.center_px[0] for o in r.objects]
    assert xs == sorted(xs)  # 同じ段なので左から右
