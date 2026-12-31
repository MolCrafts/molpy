"""OpenMM simulation scripts — ``molrs::io::openmm_script``.

:class:`OpenmmScriptWriter` writes a :class:`molpy.simulation.Simulation` as
the Python program that runs it in OpenMM, reading the structure
(:func:`molpy.io.write_pdb`) and the force field
(:meth:`molpy.io.openmm_xml.OpenmmXmlWriter.write_system`).
"""

from molpy._core import OpenmmScriptWriter

__all__ = ["OpenmmScriptWriter"]
