import json
from pathlib import Path

import numpy as np
import pytest

import molpy as mp


def _atoms() -> mp.Block:
    return mp.Block(
        {
            "id": np.array([1, 2, 3, 4], dtype=np.uint32),  # LAMMPS-style 1-based
            "element": ["C", "H", "C", "O"],
            "type": ["c3", "hc", "c3", "oh"],
            "type_id": np.array([1, 2, 1, 3], dtype=np.uint32),
            "charge": np.array([-0.1, 0.1, -0.1, -0.5]),
            "x": np.array([0.0, 1.0, 2.0, 3.0]),
            "y": np.zeros(4),
            "z": np.zeros(4),
        }
    )


#: The selection goldens every molrs binding checks (Rust, WASM, Python).
CASES = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "crates/molrs-core/src/core/select/cases.json"
    ).read_text(encoding="utf-8")
)
_UINT_COLUMNS = {"res_id", "mol_id", "atomi", "atomj"}


def _case_block(columns: dict) -> mp.Block:
    data = {}
    for name, values in columns.items():
        if isinstance(values[0], str):
            data[name] = values
        elif name in _UINT_COLUMNS:
            data[name] = np.array(values, dtype=np.uint64)
        else:
            data[name] = np.array(values, dtype=np.float64)
    return mp.Block(data)


def _case_frame() -> mp.Frame:
    frame = mp.Frame()
    frame["atoms"] = _case_block(CASES["atoms"])
    frame["bonds"] = _case_block(CASES["bonds"])
    return frame


class TestSelectionGoldens:
    @pytest.mark.parametrize("case", CASES["selections"], ids=lambda c: c["expression"])
    def test_selects_the_golden_rows(self, case):
        mask = mp.core.Selection(case["expression"]).mask(_case_frame())
        assert np.flatnonzero(mask).tolist() == case["indices"]

    @pytest.mark.parametrize("case", CASES["formulas"], ids=lambda c: c["expression"])
    def test_a_formula_yields_the_golden_values(self, case):
        values = mp.core.Formula(case["expression"]).values(_case_frame())
        np.testing.assert_allclose(values, case["values"], atol=1e-12)

    @pytest.mark.parametrize("case", CASES["errors"], ids=lambda c: c["expression"])
    def test_a_refused_expression_raises_at_its_span(self, case):
        with pytest.raises(mp.core.SelectError) as caught:
            mp.core.Selection(case["expression"]).mask(_case_frame())
        assert caught.value.span == tuple(case["span"])


class TestSelection:
    def test_masks_a_block_of_atoms(self):
        sel = mp.core.Selection("element C")
        assert sel.mask(_atoms()).tolist() == [True, False, True, False]
        assert sel.expression == "element C"

    def test_call_returns_the_filtered_block(self):
        picked = mp.core.Selection("type c3")(_atoms())
        assert isinstance(picked, mp.Block)
        assert picked["id"].tolist() == [1, 3]

    def test_a_text_value_on_a_numeric_column_raises(self):
        with pytest.raises(mp.core.SelectError, match="'type_id' holds numbers"):
            mp.core.Selection("type_id c3").mask(_atoms())

    def test_a_missing_column_raises_a_value_error(self):
        with pytest.raises(ValueError, match="no atom column 'res_name'"):
            mp.core.Selection("res_name LIG").mask(_atoms())

    def test_named_masks_are_passed_in(self):
        pocket = np.array([False, True, True, False])
        sel = mp.core.Selection("$pocket and element C")
        assert sel.mask(_atoms(), named={"pocket": pocket}).tolist() == [
            False,
            False,
            True,
            False,
        ]

    def test_neither_frame_nor_block_raises(self):
        with pytest.raises(TypeError, match="Frame or a Block"):
            mp.core.Selection("all").mask({"x": [0.0]})


class TestAtomIndexSelector:
    def test_selects_by_row_position_not_by_id(self):
        # ids are 1-based, so row 0 is id 1. Matching the id column would pick
        # only id 2 (row 1) instead.
        block = _atoms()
        sel = mp.core.AtomIndexSelector([0, 2])
        assert sel.mask(block).tolist() == [True, False, True, False]
        assert sel(block)["id"].tolist() == [1, 3]

    def test_call_and_mask_agree(self):
        block = _atoms()
        sel = mp.core.AtomIndexSelector(np.array([3, 1, 3]))
        assert sel.indices.tolist() == [1, 3]
        assert sel(block)["id"].tolist() == block[sel.mask(block)]["id"].tolist()

    def test_needs_no_id_column(self):
        block = mp.Block({"x": np.array([0.0, 1.0, 2.0])})
        assert mp.core.AtomIndexSelector([1]).mask(block).tolist() == [
            False,
            True,
            False,
        ]

    def test_an_out_of_range_index_raises(self):
        with pytest.raises(ValueError, match="out of range"):
            mp.core.AtomIndexSelector([4]).mask(_atoms())
        with pytest.raises(ValueError, match="out of range"):
            mp.core.AtomIndexSelector([4])(_atoms())

    def test_a_negative_index_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            mp.core.AtomIndexSelector([-1])

    def test_non_integer_indices_raise(self):
        with pytest.raises(TypeError):
            mp.core.AtomIndexSelector([0.5, 1.0])
        with pytest.raises(TypeError):
            mp.core.AtomIndexSelector([[0, 1]])

    def test_an_empty_selection_is_empty(self):
        assert not mp.core.AtomIndexSelector([]).mask(_atoms()).any()


class TestComposition:
    def test_and_or_not(self):
        block = _atoms()
        carbon = mp.core.Selection("element C")
        first_two = mp.core.AtomIndexSelector([0, 1])
        assert (carbon & first_two).mask(block).tolist() == [True, False, False, False]
        assert (carbon | first_two).mask(block).tolist() == [True, True, True, False]
        assert (~carbon).mask(block).tolist() == [False, True, False, True]

    def test_a_region_on_either_side(self):
        block = _atoms()
        near = mp.core.Sphere([0.0, 0.0, 0.0], 1.5)  # rows 0, 1
        carbon = mp.core.Selection("element C")
        assert (carbon & near).mask(block).tolist() == [True, False, False, False]
        assert (near & carbon).mask(block).tolist() == [True, False, False, False]
        assert (near | carbon).mask(block).tolist() == [True, True, True, False]
        assert (carbon | near)(block)["id"].tolist() == [1, 2, 3]


def test_nullable_values_do_not_match_fill_values():
    import numpy as np

    block = mp.Block({"foo": np.array([0, 0], dtype=np.int32)})
    block.set_validity("foo", [False, True])
    assert mp.core.Selection("foo 0").mask(block).tolist() == [False, True]


def test_unsigned_indices_cannot_wrap_to_negative():
    import numpy as np
    import pytest

    with pytest.raises(ValueError, match="range"):
        mp.core.AtomIndexSelector(np.array([2**64 - 1], dtype=np.uint64))
