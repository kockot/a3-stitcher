import numpy as np
import pytest
from make_example import DPI, LEFT_OF_SCAN_2, example
from PIL import Image

import a3_stitcher as st


def pages(**options):
    (a, to_a), (b, to_b) = example(**options)
    return st.Page(a, DPI), st.Page(b, DPI), to_a, to_b


def error_mm(t, to_a, to_b):
    """Largest misplacement over points of the sheet inside the overlap."""
    pts = np.array([[x, y] for x in np.linspace(LEFT_OF_SCAN_2 + 3, 207, 4)
                    for y in range(15, 285, 15)], float)
    return np.abs(st.apply(t, to_b(pts)) - to_a(pts)).max()


@pytest.fixture(scope="module")
def flat():
    return pages(shrink=0.0)


@pytest.mark.parametrize("box_a, box_b", [
    (None, None),
    ((193, 60, 209, 200), None),
    ((193, 60, 209, 200), (1, 55, 17, 205)),
])
def test_alignment(flat, box_a, box_b):
    a, b, to_a, to_b = flat
    a.box, b.box = box_a, box_b
    try:
        t, _ = st.align(a, b)
    finally:
        a.box = b.box = None
    assert error_mm(t, to_a, to_b) < 0.25
    assert st.agreement(a, b, t) > 0.85


def test_second_scan_upside_down(flat):
    a, b, to_a, to_b = flat
    turned = st.Page(np.ascontiguousarray(b.img[::-1, ::-1]), DPI)
    t, _ = st.align(a, turned)
    w, h = b.size_mm
    assert error_mm(t, to_a, lambda p: [w, h] - to_b(p)) < 0.25


def test_drawing_search_without_feature_points(flat, monkeypatch):
    a, b, to_a, to_b = flat
    monkeypatch.setattr(st, "_match_features", lambda *args: None)
    t, _ = st.align(a, b)
    assert error_mm(t, to_a, to_b) < 0.25


def test_blank_pages_are_refused():
    blank = [st.Page(np.full((2339, 1654, 3), 255, np.uint8), DPI) for _ in "ab"]
    with pytest.raises(st.StitchError):
        st.align(*blank)


def test_stretch_joins_the_border():
    a, b, _, _ = pages(shrink=2.5)
    t, _ = st.align(a, b)
    bend = st.measure_bend(a, b, t)

    def step(bend):
        """Height difference (mm) of the top border on each side of the join."""
        page = st.compose(a, b, t, 200, clean=True, bend=bend)[0].min(axis=2)
        mid = page.shape[1] // 2
        rows = [np.argmin(page[40:200, x - 5:x + 5].mean(axis=1))
                for x in (mid - 25, mid + 25)]
        return abs(int(rows[0]) - int(rows[1])) / 200 * 25.4
    assert step(None) > 1.0
    assert step(bend) < 0.4
    assert st.agreement(a, b, t, bend) > st.agreement(a, b, t)


def test_page_size(flat):
    a, b, *_ = flat
    t = st.rough_placement(a, b)
    assert st.compose(a, b, t, 100)[0].shape == (1169, 1654, 3)
    assert st.compose(a, b, t, 100, turns=1)[0].shape == (1654, 1169, 3)


@pytest.mark.parametrize("suffix", [".pdf", ".png", ".tif", ".jpg"])
def test_save(tmp_path, suffix):
    path = tmp_path / f"page{suffix}"
    st.save_image(np.full((1169, 1654, 3), 200, np.uint8), str(path), 100)
    if suffix == ".pdf":
        import pypdfium2
        pdf = pypdfium2.PdfDocument(str(path))
        size = [v / 72 * 25.4 for v in pdf[0].get_size()]
        pdf.close()
    else:
        with Image.open(path) as im:
            size = [n / float(d) * 25.4 for n, d in zip(im.size, im.info["dpi"])]
    assert size == pytest.approx([420, 297], abs=0.5)


def test_two_page_pdf(tmp_path):
    path = tmp_path / "two.pdf"
    first, second = (Image.new("RGB", (1654, 2339), c) for c in ("white", "red"))
    first.save(path, save_all=True, append_images=[second], resolution=DPI)
    assert st.page_count(path) == 2
    page = st.load_page(path, 1)
    assert page.size_mm == pytest.approx((210, 297), abs=0.5)
    assert page.img[50, 50, 0] > 200 > page.img[50, 50, 1]


def test_version_is_a_release_number():
    assert len(st.__version__.split(".")) == 3
