"""Ordered SMARTS atom labels on the copied graph."""

from __future__ import annotations

import molpy as mp
import pytest


def test_typed_copy_and_reused_rules() -> None:
    rules = (("C.O", "[#6;^2]=[#8,#16]"), ("C", "[#6]"), ("other", "*"))
    typer = mp.ff.typifier.SmartsTypifier(rules)
    graph = mp.io.smiles.read_smiles("CC(=O)N").to_atomistic()
    typed = typer.typify(graph)
    assert [a["type"] for a in typed.atoms] == ["C", "C.O", "other", "other"]
    assert all(a.get("type") is None for a in graph.atoms)
    second = mp.io.smiles.read_smiles("S=C").to_atomistic()
    assert [a["type"] for a in typer.typify(second).atoms] == ["other", "C.O"]


def test_missing_type_does_not_change_input() -> None:
    graph = mp.io.smiles.read_smiles("CO").to_atomistic()
    graph.atoms[0]["type"] = "old"
    typer = mp.ff.typifier.SmartsTypifier([("methyl", "[#6]~[#8]")])
    with pytest.raises(ValueError, match="atom 1"):
        typer.typify(graph)
    assert [a.get("type") for a in graph.atoms] == ["old", None]


@pytest.mark.parametrize(
    "rules, message",
    [
        ([], "at least one"),
        ([("", "C")], "label"),
        ([("C bad", "C")], "label"),
        ([("C@bad", "C")], "label"),
        ([("C", "[")], "rule 0"),
        ([("C", "C"), ("H", "[#1]~[%C]")], "context"),
    ],
)
def test_invalid_rules(rules: list[tuple[str, str]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        mp.ff.typifier.SmartsTypifier(rules)


def test_native_matcher_refuses_an_ignored_hook() -> None:
    with pytest.raises(TypeError, match="assign"):

        class Invalid(mp.ff.typifier.SmartsTypifier):
            def assign(self, graph: mp.core.Atomistic) -> mp.ff.typifier.TypeAssignment:
                raise AssertionError
