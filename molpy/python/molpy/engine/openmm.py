"""OpenMM simulation engine for MolPy.

:meth:`OpenmmEngine.generate_inputs` writes the inputs of a
:class:`molpy.simulation.Simulation` — the structure (PDB), the force field
with a residue template for every residue of that PDB (OpenMM XML) and the
Python script that runs every stage
(:class:`molpy.io.openmm_script.OpenmmScriptWriter`). OpenMM itself is not
needed to write them, only to run the script. :meth:`OpenmmEngine.simulate`
runs it and reads the final structure back::

    engine = OpenmmEngine(platform="CUDA")
    final = engine.simulate(frame, ff, simulation, workdir="./md")

The Python interpreter that runs the script, its environment, launcher and
time limit are the ``[engine.openmm]`` settings of molpy's configuration
(:mod:`molpy.config`); runs are logged to ``molpy.engine.openmm``.

Reference:
    Eastman, P. et al. (2017). OpenMM 7: Rapid development of high
    performance algorithms for molecular dynamics. *PLOS Comput. Biol.*
    **13**(7), e1005659.
    https://doi.org/10.1371/journal.pcbi.1005659
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from molpy.core import Element
from molpy.engine.engine import Engine
from molpy.io import read_pdb, write_pdb
from molpy.io.openmm_script import OpenmmScriptWriter
from molpy.io.openmm_xml import OpenmmXmlWriter

if TYPE_CHECKING:
    from molcfg import Config

    from molpy.core import Frame
    from molpy.ff.forcefield import ForceField
    from molpy.simulation import Simulation

#: The names of the files the engine writes, and of the final structure the
#: script writes.
PDB = "system.pdb"
FORCEFIELD = "forcefield.xml"
SCRIPT = "simulate.py"
FINAL_PDB = "final.pdb"


class OpenmmEngine(Engine):
    """OpenMM molecular dynamics engine.

    Writes the inputs of a :class:`molpy.simulation.Simulation`
    (:meth:`generate_inputs`) and runs them (:meth:`simulate`). The script
    runs under ``engine.openmm.executable`` (the Python interpreter,
    ``python`` by default) in the configured environment, which must import
    OpenMM. Settings: ``[engine.openmm]``; logger: ``molpy.engine.openmm``.

    Example::

        engine = OpenmmEngine(check_executable=False)
        paths = engine.generate_inputs(frame, ff, simulation, "./output")
        # paths["input"] (simulate.py), paths["pdb"], paths["forcefield"]
    """

    tool = "openmm"

    def __init__(
        self,
        *,
        platform: str | None = None,
        config: Config | None = None,
        workdir: str | Path | None = None,
        check_executable: bool = True,
    ) -> None:
        """Initialise the OpenMM engine.

        Args:
            platform: The OpenMM platform the script runs on (``"CUDA"``,
                ``"OpenCL"``, ``"CPU"``, ``"Reference"``); ``None`` lets
                OpenMM choose the fastest it has.
            config: molpy's configuration; ``None`` loads it (see
                :class:`~molpy.engine.Engine`).
            workdir: Default working directory.
            check_executable: Verify the executable is available.
        """
        super().__init__(
            config=config, workdir=workdir, check_executable=check_executable
        )
        self.platform = platform

    # ------------------------------------------------------------------
    # Abstract method implementations
    # ------------------------------------------------------------------

    def _get_default_extension(self) -> str:
        """Return ``".py"`` — the extension for generated simulation scripts.

        Returns:
            ``".py"``
        """
        return ".py"

    def _execute(
        self,
        run_dir: Path,
        input_file: Path,
        *,
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """Run the Python simulation script *input_file* in *run_dir*.

        Builds the command::

            [launcher...] python simulate.py

        OpenMM must be importable in the configured Python interpreter.

        Raises:
            ToolError: The script could not start, timed out, or (with
                *check*) exited non-zero.
        """
        return self.run_command(
            self.command([input_file.name]),
            cwd=run_dir,
            capture_output=capture_output,
            check=check,
        )

    def generate_inputs(
        self,
        frame: Frame,
        forcefield: ForceField,
        simulation: Simulation,
        output_dir: str | Path,
    ) -> dict[str, Path]:
        """Write the OpenMM inputs that run *simulation* on *frame*.

        Files written: ``system.pdb`` (:func:`molpy.io.write_pdb`),
        ``forcefield.xml`` (:meth:`molpy.io.openmm_xml.OpenmmXmlWriter.write_system`:
        the force field plus a ``<Residue>`` template for every residue of
        that PDB, what ``ForceField.createSystem`` matches the topology
        against) and ``simulate.py``
        (:class:`molpy.io.openmm_script.OpenmmScriptWriter`): every stage,
        then the final structure to ``final.pdb``.

        What OpenMM cannot run — an algorithm it lacks, a barostat or a
        periodic method for a frame without a periodic box — is refused by
        name before any file is written.

        Args:
            frame: Typed structure (string ``type`` and ``element`` atom
                columns, ``bonds``) with atom positions; periodic when it has
                a periodic box.
            forcefield: A force field holding an atom type for every ``type``
                the frame names.
            simulation: What to run.
            output_dir: Directory where files are written (created if absent).

        Returns:
            ``{"input", "pdb", "forcefield"}`` mapped to the written paths;
            ``"input"`` is the script :meth:`run` takes.

        Raises:
            molpy.ff.ir.NoEngineFormError: What OpenMM cannot state, by name.
            ValueError: A value OpenMM cannot take, a force field its XML
                cannot hold.
        """
        frame = frame.copy()
        Element.fill_symbols(frame)
        out = Path(output_dir)
        # Every text is rendered before any file is written: a refusal
        # leaves the directory as it was.
        script = bytearray()
        OpenmmScriptWriter(
            PDB, FORCEFIELD, platform=self.platform, final_pdb=FINAL_PDB
        ).write(script, simulation, forcefield, frame)
        xml = bytearray()
        OpenmmXmlWriter().write_system(xml, forcefield, frame)
        out.mkdir(parents=True, exist_ok=True)
        paths = {
            "input": out / SCRIPT,
            "pdb": out / PDB,
            "forcefield": out / FORCEFIELD,
        }
        write_pdb(paths["pdb"], frame)
        paths["forcefield"].write_bytes(xml)
        paths["input"].write_bytes(script)
        self.logger.info(
            "inputs written",
            output_dir=str(out),
            files={key: path.name for key, path in paths.items()},
            platform=self.platform,
        )
        return paths

    def simulate(
        self,
        frame: Frame,
        forcefield: ForceField,
        simulation: Simulation,
        *,
        workdir: str | Path | None = None,
        capture_output: bool = False,
    ) -> Frame:
        """Run *simulation* on *frame* and return its final state.

        Writes the inputs (:meth:`generate_inputs`), runs the script, and
        reads ``final.pdb`` back: a copy of *frame* with the final
        coordinates (by row) and, for a periodic frame, the final box.
        *frame* is not changed.

        Args:
            frame: The typed structure, as :meth:`generate_inputs` takes it.
            forcefield: The force field its ``type`` labels name.
            simulation: What to run.
            workdir: The run directory; ``None`` is :attr:`workdir`, else a
                new temporary directory.
            capture_output: Capture the script's stdout/stderr.

        Returns:
            The final state, a new :class:`~molpy.Frame`.

        Raises:
            molpy.ff.ir.NoEngineFormError: What OpenMM cannot state.
            ToolError: The script failed, or wrote no ``final.pdb``.
        """
        run_dir = self._run_directory(workdir)
        paths = self.generate_inputs(frame, forcefield, simulation, run_dir)
        self.run(paths["input"], workdir=run_dir, capture_output=capture_output)
        final = self._written(run_dir / FINAL_PDB)
        self.logger.info("simulation finished", run_dir=str(run_dir))
        return self._with_final_state(frame, read_pdb(final), by_id=False)
