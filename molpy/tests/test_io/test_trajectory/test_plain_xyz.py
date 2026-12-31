"""Plain XYZ has an opaque title, even when it contains key/value pairs."""

import pytest

import molpy as mp


def test_plain_xyz_preserves_header_and_numeric_precision() -> None:
    data = b"1\r\nProperties=species:S:1:pos:R:3 energy=-2\r\nC 1.00000000000003 2 3\r\n1\nB\nH 3 4 5\n"
    with mp.io.xyz.XyzReader(data) as frames:
        frames.set_plain(True)
        assert len(frames) == 2
        assert frames[0].meta["comment"] == "Properties=species:S:1:pos:R:3 energy=-2"
        assert frames[0].coords[0, 0] == 1.00000000000003
        assert [f["atoms"]["element"][0] for f in frames] == ["C", "H"]
        frames.set_plain(False)
        assert frames[0].meta["energy"] == -2
    with pytest.raises(ValueError, match="closed"):
        frames.set_plain(True)


@pytest.mark.parametrize("row", [b"H 1 2 nan", b"H 1 2 3 extra", b"H 1 2"])
def test_plain_xyz_rejects_invalid_atomic_rows(row: bytes) -> None:
    with mp.io.xyz.XyzReader(b"1\n\n" + row) as frames:
        frames.set_plain(True)
        with pytest.raises(ValueError):
            next(frames)
