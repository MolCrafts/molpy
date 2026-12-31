"""GROMACS molecular dynamics engine.

Wraps `GROMACS <https://www.gromacs.org>`_. :meth:`GromacsEngine.generate_inputs`
writes the input set of a :class:`molpy.simulation.Simulation` — coordinates
(``.gro``), the whole topology (``.top``: directives, one ``[ moleculetype ]``
per molecule, ``[ system ]`` and ``[ molecules ]``) and one ``.mdp`` per stage
(:class:`molpy.io.gromacs.GromacsMdpWriter`). :meth:`GromacsEngine.run`
takes one ``.mdp`` as its input script and runs::

    gmx grompp -f <mdp> -c <structure> [-t <checkpoint>] -p <prefix>.top -o <stem>.tpr
    [launcher...] gmx mdrun -deffnm <stem>

``<structure>`` is ``<prefix>.gro`` for the first stage; a later stage starts
from the structure the stage before it wrote (``mdrun -deffnm em`` writes
``em.gro``), and after a dynamics stage from its checkpoint too, which
carries the velocities (``nvt.cpt``). :meth:`GromacsEngine.simulate` chains
every stage that way and reads the last structure back::

    final = engine.simulate(frame, ff, simulation, workdir=d)

Only ``mdrun`` runs under the launcher; ``grompp`` is a serial preprocessor.
The executable, launcher, environment and time limit (per step) are the
``[engine.gromacs]`` settings of molpy's configuration (:mod:`molpy.config`);
each step is logged to ``molpy.engine.gromacs`` with ``step="grompp"`` or
``step="mdrun"``.

Reference:
    Abraham, M. J. et al. (2015). GROMACS: High performance molecular
    simulations through multi-level parallelism from laptops to
    supercomputers. *SoftwareX* **1–2**, 19–25.
    https://doi.org/10.1016/j.softx.2015.06.001
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from molpy.core import Element
from molpy.engine.engine import Engine
from molpy.io import read_gro, write_gro
from molpy.io.gromacs import GromacsMdpWriter, GromacsTopForcefieldWriter
from molpy.simulation import Dynamics

if TYPE_CHECKING:
    from molcfg import Config
    from molpy.core import Frame
    from molpy.ff.forcefield import ForceField
    from molpy.simulation import Simulation

    from molpy.engine.script import Script


class GromacsEngine(Engine):
    """GROMACS molecular dynamics engine.

    The executable is the ``gmx`` driver, ``engine.gromacs.executable``
    (``gmx`` by default; ``gmx_mpi``, …). An input script is an ``.mdp``
    file; :meth:`generate_inputs` writes the structure and topology it is run
    against.

    Example::

        engine = GromacsEngine()
        final = engine.simulate(frame, ff, simulation, workdir="./md")
    """

    tool = "gromacs"

    def __init__(
        self,
        *,
        prefix: str = "system",
        config: Config | None = None,
        workdir: str | Path | None = None,
        check_executable: bool = True,
    ) -> None:
        """Initialise the GROMACS engine.

        Args:
            prefix: Stem of the ``.top`` :meth:`run` passes to ``grompp``,
                and of the ``.gro`` it starts a first stage from (what
                :meth:`generate_inputs` writes).
            config: molpy's configuration; ``None`` loads it (see
                :class:`~molpy.engine.Engine`).
            workdir: Default working directory.
            check_executable: Verify the executable is available.
        """
        super().__init__(
            config=config, workdir=workdir, check_executable=check_executable
        )
        self.prefix = prefix

    def _get_default_extension(self) -> str:
        """Return ``".mdp"`` — a GROMACS run-parameter file."""
        return ".mdp"

    def run(
        self,
        scripts: Script | Path | Sequence[Script | Path],
        *,
        workdir: str | Path | None = None,
        structure: str | Path | None = None,
        checkpoint: str | Path | None = None,
        capture_output: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """``grompp`` then ``mdrun`` the ``.mdp`` *scripts* starts with.

        As :meth:`Engine.run <molpy.engine.Engine.run>`, plus the structure
        (and checkpoint) the stage starts from.

        Args:
            scripts: The ``.mdp`` (first) and any files written beside it.
            workdir: Working directory for this run (see
                :meth:`Engine.run <molpy.engine.Engine.run>`).
            structure: The coordinates ``grompp -c`` reads, relative to the
                run directory: ``None`` is ``<prefix>.gro`` (a first stage);
                a later stage names the previous stage's output, e.g.
                ``"em.gro"`` after ``em.mdp``.
            checkpoint: The checkpoint ``grompp -t`` reads the velocities
                from, relative to the run directory (``"nvt.cpt"`` after a
                dynamics stage ``nvt``); ``None`` reads none.
            capture_output: Capture stdout/stderr.
            check: Raise :class:`molpy.tool.ToolError` on a non-zero exit.

        Raises:
            TypeError: If a script is a ``str``.
            ValueError: If *scripts* is an empty list.
            ToolError: A step could not start, timed out, or (with *check*)
                exited non-zero.
        """
        run_dir, input_file = self._write_scripts(scripts, workdir)
        return self._grompp_mdrun(
            run_dir,
            input_file,
            structure=str(structure) if structure is not None else None,
            checkpoint=str(checkpoint) if checkpoint is not None else None,
            capture_output=capture_output,
            check=check,
        )

    def _execute(
        self,
        run_dir: Path,
        input_file: Path,
        *,
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """``grompp`` then ``mdrun`` *input_file* from ``<prefix>.gro``."""
        return self._grompp_mdrun(
            run_dir,
            input_file,
            structure=None,
            checkpoint=None,
            capture_output=capture_output,
            check=check,
        )

    def _grompp_mdrun(
        self,
        run_dir: Path,
        input_file: Path,
        *,
        structure: str | None,
        checkpoint: str | None,
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """Run ``grompp`` then ``mdrun`` for the ``.mdp`` *input_file*.

        ``grompp`` reads *structure* (``<prefix>.gro`` when ``None``) and
        *checkpoint* (when given), and runs without the launcher; a failed ``mdrun`` carries the tail of
        ``<stem>.log``.

        Raises:
            ToolError: A step could not start, timed out, or (with *check*)
                exited non-zero.
        """
        stem = input_file.stem
        grompp = self.command(
            [
                "grompp",
                "-f",
                input_file.name,
                "-c",
                structure if structure is not None else f"{self.prefix}.gro",
                *(["-t", checkpoint] if checkpoint is not None else []),
                "-p",
                f"{self.prefix}.top",
                "-o",
                f"{stem}.tpr",
            ],
            launch=False,
        )
        done = self.run_command(
            grompp,
            cwd=run_dir,
            capture_output=capture_output,
            check=check,
            step="grompp",
        )
        if done.returncode != 0:
            return done
        return self.run_command(
            self.command(["mdrun", "-deffnm", stem]),
            cwd=run_dir,
            capture_output=capture_output,
            check=check,
            log=run_dir / f"{stem}.log",
            step="mdrun",
        )

    def generate_inputs(
        self,
        frame: Frame,
        forcefield: ForceField,
        simulation: Simulation,
        output_dir: str | Path,
    ) -> dict[str, Path]:
        """Write the GROMACS input set that runs *simulation* on *frame*.

        Files written (with the engine's ``prefix``, ``"system"`` by
        default): ``system.gro`` (the initial structure), ``system.top``
        (the whole topology, what ``grompp -p`` reads:
        :meth:`molpy.io.gromacs.GromacsTopForcefieldWriter.write_system`)
        and ``<stage>.mdp`` for every stage of *simulation*
        (:class:`molpy.io.gromacs.GromacsMdpWriter`), its nonbonded
        settings the force field's.

        What GROMACS cannot run — an algorithm it lacks, a frame without a
        periodic box (its Verlet cutoff scheme simulates periodic systems
        only) — is refused by name before any file is written.

        Args:
            frame: The typed structure (``Atomistic.to_frame()`` for a graph)
                with its angles and dihedrals (``generate_topology``): GROMACS
                excludes every pair within three bonds, and those rows are
                how the pair list knows them. Its atoms' ``mol_id`` splits it
                into molecules, and its periodic box is the ``.gro`` box.
            forcefield: The force field the frame's types name.
            simulation: What to run.
            output_dir: Directory for the files (created if absent).

        Returns:
            ``"gro"``, ``"top"`` and ``"<stage>.mdp"`` for every stage,
            mapped to the written paths, and ``"input"``: the first stage's
            ``.mdp``, the one :meth:`run` starts from ``<prefix>.gro``.

        Raises:
            molpy.ff.ir.NoEngineFormError: What GROMACS cannot state, by name.
            ValueError: A value GROMACS cannot take, a topology the writer
                refuses.
        """
        frame = frame.copy()
        Element.fill_symbols(frame)
        out = Path(output_dir)
        # Every text is rendered before any file is written: a refusal
        # leaves the directory as it was.
        writer = GromacsMdpWriter()
        mdps: dict[str, bytearray] = {}
        for stage in simulation.stages:
            mdps[f"{stage.name}.mdp"] = bytearray()
            writer.write(
                mdps[f"{stage.name}.mdp"], simulation, stage.name, forcefield, frame
            )
        top = bytearray()
        GromacsTopForcefieldWriter().write_system(top, forcefield, frame)
        out.mkdir(parents=True, exist_ok=True)
        paths = {"gro": out / f"{self.prefix}.gro", "top": out / f"{self.prefix}.top"}
        write_gro(paths["gro"], frame)
        paths["top"].write_bytes(top)
        for name, text in mdps.items():
            paths[name] = out / name
            paths[name].write_bytes(text)
        paths["input"] = out / f"{simulation.stages[0].name}.mdp"
        self.logger.info(
            "inputs written",
            output_dir=str(out),
            files={key: path.name for key, path in paths.items()},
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

        Writes the input set (:meth:`generate_inputs`), then ``grompp`` +
        ``mdrun`` every stage in order: the first from ``<prefix>.gro``,
        each later one from the ``.gro`` the stage before it wrote, and
        after a dynamics stage from its checkpoint too (an energy
        minimisation writes none). The last stage's ``.gro`` is read back: a
        copy of *frame* with its coordinates (by row) and box. *frame* is
        not changed.

        Args:
            frame: The typed structure, as :meth:`generate_inputs` takes it.
            forcefield: The force field its ``type`` labels name.
            simulation: What to run.
            workdir: The run directory; ``None`` is :attr:`workdir`, else a
                new temporary directory.
            capture_output: Capture GROMACS's stdout/stderr.

        Returns:
            The final state, a new :class:`~molpy.Frame`.

        Raises:
            molpy.ff.ir.NoEngineFormError: What GROMACS cannot state.
            ToolError: A step failed, or the last stage wrote no ``.gro``;
                the error carries the tail of its log.
        """
        run_dir = self._run_directory(workdir)
        paths = self.generate_inputs(frame, forcefield, simulation, run_dir)
        structure: str | None = None
        checkpoint: str | None = None
        for stage in simulation.stages:
            mdp = paths[f"{stage.name}.mdp"]
            self._grompp_mdrun(
                run_dir,
                mdp,
                structure=structure,
                checkpoint=checkpoint,
                capture_output=capture_output,
                check=True,
            )
            structure = self._written(
                run_dir / f"{stage.name}.gro", log=run_dir / f"{stage.name}.log"
            ).name
            checkpoint = (
                self._written(
                    run_dir / f"{stage.name}.cpt", log=run_dir / f"{stage.name}.log"
                ).name
                if isinstance(stage, Dynamics)
                else None
            )
        self.logger.info("simulation finished", run_dir=str(run_dir))
        final = read_gro(run_dir / f"{simulation.stages[-1].name}.gro")
        return self._with_final_state(frame, final, by_id=False)
