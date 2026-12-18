"""Joung and Cheatham monovalent ions on the Python graph boundary."""

import numpy as np
import pytest

import molpy as mp


def test_monovalent_ions_and_selected_pair_rows() -> None:
    mol = mp.io.smiles.read_smiles("[Cl-].[Na+].[Cl-]").to_atomistic()
    typing = mp.ff.typifier.JoungCheathamTypifier(water_model="tip3p")
    assert typing.water_model == "tip3p"
    out = typing.typify(mol).to_frame()["atoms"]
    np.testing.assert_array_equal(out["type"], ["Cl-", "Na+", "Cl-"])
    np.testing.assert_array_equal(out["mass"], [35.45, 22.99, 35.45])
    np.testing.assert_array_equal(out["charge"], [-1.0, 1.0, -1.0])
    params = {t.name: t.params for t in typing.forcefield().get_types("pair")}
    assert set(params) == {"Cl-", "Na+"}
    assert params["Cl-"]["sigma"] * 2 ** (1 / 6) == pytest.approx(2 * 2.513)
    assert params["Na+"]["epsilon"] == pytest.approx(0.0874393)
    assert "type" not in mol.atoms[0]


def test_ion_model_requires_a_supported_water_model_and_free_ions() -> None:
    with pytest.raises(ValueError, match="water model"):
        mp.ff.typifier.JoungCheathamTypifier(water_model="other")  # type: ignore[arg-type]
    typing = mp.ff.typifier.JoungCheathamTypifier(water_model="spce")
    for smiles in ("Cl", "[Cl+]", "[Mg+2]", "[NH4+]", "CCl", "[Cl-].[H]"):
        with pytest.raises(ValueError):
            typing.typify(mp.io.smiles.read_smiles(smiles).to_atomistic())
    assert not typing.forcefield().get_types("pair")
