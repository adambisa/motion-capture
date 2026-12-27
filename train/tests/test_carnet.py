import io
import zipfile

import numpy as np
import pytest

from carnet.prepare_data import unpack
from carnet.train import CROP, crop
from handnet.remote_zip import Member


@pytest.mark.parametrize("seed", range(40))
def test_crop_keeps_the_box_on_the_car(seed: int) -> None:
    """However a crop is zoomed, mirrored and turned, the box still fits the white car."""
    image = np.zeros((1200, 1600, 3), np.uint8)
    image[500:560, 700:840] = 255
    boxes = np.array([[700, 500, 140, 60]], np.float32)

    view, found = crop(image, boxes, np.random.default_rng(seed))

    assert view.shape == (CROP, CROP, 3)
    ys, xs = np.nonzero(view[..., 0] > 127)
    if len(found) == 0:
        return  # the car is out of view, or mostly cut off
    x, y, w, h = found[0]
    drawn = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    np.testing.assert_allclose([x, y, x + w, y + h], drawn, atol=2)


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_unpack_reads_one_file_from_a_zip(method: int) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as z:
        z.writestr("a.txt", b"first")
        z.writestr("b.txt", b"0 0.5 0.5 0.1 0.1\n" * 20)
        info = z.getinfo("b.txt")
    member = Member("b.txt", info.header_offset, info.compress_size, method)
    assert unpack(buffer.getvalue(), info.header_offset, member) == b"0 0.5 0.5 0.1 0.1\n" * 20
