"""LAMMPS molecular dynamics engine.

Wraps the `LAMMPS <https://www.lammps.org>`_ molecular dynamics code.
The engine writes an input script to the working directory and runs::

    [launcher...] lmp -in <input> -log log.lammps -screen none

The ``-screen none`` flag suppresses duplicate stdout output; all
per-timestep data is written exclusively to *log.lammps*.

:meth:`LammpsEngine.generate_inputs` writes the deck of a
:class:`molpy.simulation.Simulation` — data file, force-field settings and
input script, for a periodic frame or a box-free one — and
:meth:`LammpsEngine.simulate` runs it and reads the final state back.

The executable, MPI / scheduler launcher, environment and time limit are the
``[engine.lammps]`` settings of molpy's configuration (:mod:`molpy.config`)::

    [engine.lammps]
    executable = "lmp_mpi"
    launcher = ["mpirun", "-np", "16"]

Reference:
    Thompson, A. P. et al. (2022). LAMMPS — A flexible simulation tool for
    particle-based materials modeling. *Comput. Phys. Commun.* **271**, 108171.
    https://doi.org/10.1016/j.cpc.2021.108171
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from molpy.engine.engine import Engine
from molpy.io import read_lammps_data, write_lammps_data
from molpy.io.lammps import (
    LammpsForcefieldWriter,
    LammpsInputWriter,
    infer_lammps_atom_style,
)

if TYPE_CHECKING:
    from molcfg import Config

    from molpy.core import Frame
    from molpy.ff.forcefield import ForceField
    from molpy.simulation import Simulation

# Common LAMMPS binary names, tried in order when none is configured.
_LAMMPS_CANDIDATES = ("lmp", "lmp_serial", "lmp_mpi")


class LammpsEngine(Engine):
    """LAMMPS molecular dynamics engine.

    Runs LAMMPS input scripts.  The engine binary is typically named ``lmp``,
    ``lmp_serial``, or ``lmp_mpi`` depending on the build; with no
    ``engine.lammps.executable`` configured, the first of those found in the
    engine's environment is used, so ``LammpsEngine()`` works out of the box
    on a typical install.  Settings: ``[engine.lammps]``; logger:
    ``molpy.engine.lammps``.

    Example:
        >>> from molpy.config import load_config
        >>> from molpy.engine import LammpsEngine, Script
        >>>
        >>> script = Script.from_text("input", "units real\\natom_style full\\nrun 0\\n")
        >>> engine = LammpsEngine(check_executable=False)
        >>> result = engine.run(script, workdir="./calc")
        >>> print(result.returncode)
        0

        MPI execution, as a run override::

            config = load_config(
                {"engine": {"lammps": {"launcher": ["mpirun", "-np", "16"]}}}
            )
            result = LammpsEngine(config=config).run(script, workdir="./calc")
    """

    tool = "lammps"

    def __init__(
        self,
        *,
        prefix: str = "system",
        units: str = "real",
        atom_style: str | None = None,
        kspace_style: str | None = None,
        config: Config | None = None,
        workdir: str | Path | None = None,
        check_executable: bool = True,
    ) -> None:
        """Initialise the LAMMPS engine.

        Args:
            prefix: Stem of the deck's file names.
            units: The deck's LAMMPS ``units`` style — ``"real"``,
                ``"metal"`` or ``"lj"`` — every value is converted to.
            atom_style: The ``atom_style``; ``None`` is the one the frame's
                atom columns hold (:func:`molpy.io.lammps.infer_lammps_atom_style`).
            kspace_style: The long-range solver line without the command, for
                a force field whose Coulomb is long-range; ``None`` is
                ``pppm 1.0e-4``.
            config: molpy's configuration; ``None`` loads it (see
                :class:`~molpy.engine.Engine`).
            workdir: Default working directory.
            check_executable: Verify the executable is available.
        """
        super().__init__(
            config=config, workdir=workdir, check_executable=check_executable
        )
        self.prefix = prefix
        self.units = units
        self.atom_style = atom_style
        self.kspace_style = kspace_style

    def _default_executable(self) -> str:
        """The first of ``lmp``, ``lmp_serial``, ``lmp_mpi`` in the environment.

        ``lmp`` when none is found (``check_executable`` then reports it).
        """
        return next(
            (
                c
                for c in _LAMMPS_CANDIDATES
                if self.environment.resolve_executable(c, logger=self.logger)
                is not None
            ),
            _LAMMPS_CANDIDATES[0],
        )

    def _get_default_extension(self) -> str:
        """Return ``".lmp"`` — the conventional LAMMPS input extension.

        Returns:
            ``".lmp"``
        """
        return ".lmp"

    def _execute(
        self,
        run_dir: Path,
        input_file: Path,
        *,
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """Run LAMMPS on *input_file* in *run_dir*.

        Builds the command::

            [launcher...] lmp -in <input_file> -log log.lammps -screen none

        ``-screen none`` prevents LAMMPS from writing timestep data to stdout
        (it still goes to *log.lammps*), avoiding pipe-buffer deadlocks when
        the caller captures output; a failure carries the log's tail.

        Raises:
            ToolError: LAMMPS could not start, timed out, or (with *check*)
                exited non-zero.
        """
        command = self.command(
            ["-in", input_file.name, "-log", "log.lammps", "-screen", "none"]
        )
        return self.run_command(
            command,
            cwd=run_dir,
            capture_output=capture_output,
            check=check,
            log=run_dir / "log.lammps",
        )

    # ------------------------------------------------------------------
    # The deck of a simulation
    # ------------------------------------------------------------------

    def generate_inputs(
        self,
        frame: Frame,
        forcefield: ForceField,
        simulation: Simulation,
        output_dir: str | Path,
    ) -> dict[str, Path]:
        """Write the LAMMPS deck that runs *simulation* on *frame*.

        Files written (with the engine's ``prefix``, ``"system"`` by default):

        * ``system.data`` — the structure (:func:`molpy.io.write_lammps_data`).
        * ``system.in.settings`` — the force field's styles and coefficients
          (:class:`molpy.io.lammps.LammpsForcefieldWriter`), without
          ``units``: the input states it.
        * ``system.in`` — the input script
          (:class:`molpy.io.lammps.LammpsInputWriter`): every stage of
          *simulation*, then ``write_data final.data``.

        The three are written in the engine's ``units``; *simulation*'s
        values are converted to them. What LAMMPS cannot run — an algorithm it lacks, a
        long-range solver for a frame without a periodic box — is refused by
        name before any file is written.

        Args:
            frame: The typed structure; periodic when it has a periodic box,
                else shrink-wrapped (``boundary s s s``).
            forcefield: The force field its ``type`` labels name.
            simulation: What to run.
            output_dir: Directory for the deck (created if absent).

        Returns:
            ``{"input", "data", "settings"}`` mapped to the written paths.

        Raises:
            molpy.ff.ir.NoEngineFormError: What LAMMPS cannot state, by name.
            ValueError: Units LAMMPS has no style for, a value out of its
                range, an atom style the frame does not hold.
        """
        frame = _with_masses(frame, forcefield)
        style = self.atom_style or infer_lammps_atom_style(frame)
        units = self.units
        paths = {
            "input": Path(output_dir) / f"{self.prefix}.in",
            "data": Path(output_dir) / f"{self.prefix}.data",
            "settings": Path(output_dir) / f"{self.prefix}.in.settings",
        }
        # Every text is rendered before any file is written: a refusal
        # leaves the directory as it was.
        script = bytearray()
        LammpsInputWriter(
            paths["data"].name,
            paths["settings"].name,
            units=units,
            atom_style=style,
            kspace_style=self.kspace_style,
            final_data=FINAL_DATA,
        ).write(script, simulation, forcefield, frame)
        settings = bytearray()
        LammpsForcefieldWriter(frame, skip_units=True, units=units).write(
            settings, forcefield
        )
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        write_lammps_data(paths["data"], frame, atom_style=style, units=units)
        paths["settings"].write_bytes(settings)
        paths["input"].write_bytes(script)
        self.logger.info(
            "inputs written",
            output_dir=str(output_dir),
            files={key: path.name for key, path in paths.items()},
            units=units,
            atom_style=style,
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

        Writes the deck (:meth:`generate_inputs`), runs
        LAMMPS on it, and reads ``final.data`` back: a copy of *frame* with
        the final coordinates (matched by atom ``id``) and, for a periodic
        frame, the final box. *frame* is not changed.

        Args:
            frame: The typed structure.
            forcefield: The force field its ``type`` labels name.
            simulation: What to run.
            workdir: The run directory; ``None`` is :attr:`workdir`, else a
                new temporary directory.
            capture_output: Capture LAMMPS's stdout/stderr.

        Returns:
            The final state, a new :class:`~molpy.Frame`.

        Raises:
            molpy.ff.ir.NoEngineFormError: What LAMMPS cannot state.
            ToolError: LAMMPS failed, or wrote no ``final.data``; the error
                carries the tail of ``log.lammps``.
        """
        run_dir = self._run_directory(workdir)
        paths = self.generate_inputs(frame, forcefield, simulation, run_dir)
        self.run(paths["input"], workdir=run_dir, capture_output=capture_output)
        final = self._written(run_dir / FINAL_DATA, log=run_dir / "log.lammps")
        self.logger.info("simulation finished", run_dir=str(run_dir))
        # write_data names its style (`Atoms # full`), which the reader reads.
        return self._with_final_state(frame, read_lammps_data(final), by_id=True)


#: The data file the input script writes the final state to.
FINAL_DATA = "final.data"


def _with_masses(frame: Frame, forcefield: ForceField) -> Frame:
    """*frame* with a ``mass`` column from *forcefield*'s atom types, which a
    data file needs, when it has none."""
    if "atoms" not in frame or "mass" in frame["atoms"]:
        return frame
    masses = {
        t.name: t.params["mass"]
        for style in forcefield.get_styles("atom")
        for t in style.get_types()
        if "mass" in t.params
    }
    new = frame.copy()
    atoms = new["atoms"]
    labels = atoms["type"] if "type" in atoms else atoms["type_id"]
    atoms["mass"] = [masses[str(name)] for name in labels]
    return new
