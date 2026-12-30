# Explicitly bound periodic impropers, including the source's outer-atom order.
def _add_bound_impropers(system, data, sites, bonds, terms):
    import openmm

    atoms = {(a.residue.index, data.atomTemplateIndexes[a]): a for a in data.atoms}
    if len(atoms) != len(sites):
        raise ValueError("Bound improper topology has a different atom count")
    ids = []
    for residue, slot, atom_type in sites:
        atom = atoms.get((residue, slot))
        if atom is None or data.atomType[atom] != atom_type:
            raise ValueError("Bound improper has a different residue template or atom type")
        ids.append(atom.index)
    expected = {tuple(sorted((ids[i], ids[j]))) for i, j in bonds}
    if expected != {tuple(sorted((b.atom1, b.atom2))) for b in data.bonds}:
        raise ValueError("Bound improper topology has different bonds")
    force = openmm.PeriodicTorsionForce()
    force.setName("Bound periodic impropers")
    for endpoints, period, phase, amplitude in terms:
        force.addTorsion(*(ids[i] for i in endpoints), period, float(phase), float(amplitude))
    system.addForce(force)
