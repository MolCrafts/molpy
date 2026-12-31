# Used by the MolPy OpenMM XML writer in a ForceField <Script>.
def _install_special_pairs(system, data, energy, weights, scale_name, cutoff_name):
    import openmm
    from openmm import unit
    from openmm.app.forcefield import _findBondsForExclusions

    sources = [f for f in system.getForces() if isinstance(f, openmm.CustomNonbondedForce)
               and f.getEnergyFunction() == energy]
    if len(sources) != 1:
        raise ValueError("Cannot identify the nonbonded force for the scaled pair expression")
    source = sources[0]
    main, *definitions = energy.split(";")
    factor = scale_name
    if source.getNonbondedMethod() != openmm.CustomNonbondedForce.NoCutoff:
        factor += "*step("+cutoff_name+"-r)"
    expr = ";".join([factor+"*("+main+")", *definitions, "r=distance(p1,p2)"])
    special = openmm.CustomCompoundBondForce(2, expr)
    special.setName("Scaled "+source.getName())
    special.setUsesPeriodicBoundaryConditions(source.usesPeriodicBoundaryConditions())
    for i in range(source.getNumGlobalParameters()):
        special.addGlobalParameter(source.getGlobalParameterName(i), source.getGlobalParameterDefaultValue(i))
    if source.getNonbondedMethod() != openmm.CustomNonbondedForce.NoCutoff:
        special.addGlobalParameter(cutoff_name, source.getCutoffDistance().value_in_unit(unit.nanometer))
    for i in range(source.getNumTabulatedFunctions()):
        f = source.getTabulatedFunction(i)
        special.addTabulatedFunction(source.getTabulatedFunctionName(i),
                                     openmm.Discrete2DFunction(*f.getFunctionParameters()))
    for suffix in ("1", "2"):
        for i in range(source.getNumPerParticleParameters()):
            special.addPerBondParameter(source.getPerParticleParameterName(i)+suffix)
    special.addPerBondParameter(scale_name)
    parameters = [tuple(source.getParticleParameters(i)) for i in range(source.getNumParticles())]
    neighbors = [set() for _ in parameters]
    for i, j in _findBondsForExclusions(data, system):
        neighbors[i].add(j)
        neighbors[j].add(i)
    for i in range(len(neighbors)):
        reached = {i}
        shell = {i}
        for scale in weights:
            shell = {k for j in shell for k in neighbors[j]} - reached
            reached.update(shell)
            if scale:
                for j in sorted(shell):
                    if j > i:
                        special.addBond([i, j], parameters[i]+parameters[j]+(scale,))
    system.addForce(special)
