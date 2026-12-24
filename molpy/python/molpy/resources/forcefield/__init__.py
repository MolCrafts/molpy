"""Bundled force-field files; locate them with :func:`molpy.resources.get_path`.

* ``tip3p.xml`` — TIP3P water, an OpenMM force-field XML
  (``mp.io.read_openmm_forcefield(get_path("forcefield/tip3p.xml"))``).

OPLS-AA, CL&P (``mp.ff.typifier.OplsAaTypifier.clp()``) and the CL&Pol Drude table (``mp.builder.DrudeBuilder().polarizability``)
ship with molpy.
"""
