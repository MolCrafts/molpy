"""
Engine base classes for molecular simulation engines.

Provides :class:`Engine`, an abstract base for running external computational
chemistry programs (LAMMPS, CP2K, OpenMM, …).  Each concrete engine handles
command construction, file management, and subprocess execution for its
specific program.

The LAMMPS, GROMACS and OpenMM engines are used in three ways:

1. **Generate** — write the inputs of a :class:`molpy.simulation.Simulation`
   without running anything (``paths["input"]`` is the runnable input)::

       paths = engine.generate_inputs(frame, ff, simulation, "./output")

2. **Simulate** — write the inputs, run every stage and read the final
   structure back::

       final = engine.simulate(frame, ff, simulation, workdir="./calc")

3. **Execute** — run scripts written by hand::

       result = engine.run(script, workdir="./calc")

MPI and job-scheduler launchers, the executable, its conda / venv
environment, environment variables and time limit are the engine's
``engine.<name>`` settings in molpy's configuration (:mod:`molpy.config`),
resolved by the :class:`~molpy.tool.tool.Tool` core every external program
shares::

    # molpy.toml
    [engine.lammps]
    launcher = ["mpirun", "-np", "16"]

Every subprocess an engine starts is logged to ``molpy.engine.<name>``
(:mod:`mollog`), and every failure is a :class:`molpy.tool.ToolError`.
"""

from __future__ import annotations

import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from molpy.engine.script import Script
from molpy.tool.process import ToolError, tail_of
from molpy.tool.tool import Tool

if TYPE_CHECKING:
    from molcfg import Config

    from molpy.core import Frame


class Engine(Tool, ABC):
    """Abstract base class for computational chemistry engines.

    Concrete subclasses name their configuration table in :attr:`tool`
    (``"lammps"`` reads ``[engine.lammps]``, falling back to ``[engine]``) and
    implement :meth:`_execute` and :meth:`_get_default_extension`. The
    :class:`~molpy.tool.tool.Tool` core resolves the settings, environment,
    executable, launcher, environment variables, time limit and logger; this
    class writes the scripts into the run directory.

    Args:
        config: molpy's configuration (:func:`molpy.config.load_config`);
            ``None`` loads it (package defaults, user and project files).
        workdir: Default working directory.  ``None`` creates a temporary
            directory on each :meth:`run` call.
        check_executable: Verify the executable is available at construction
            time (system ``PATH`` or the configured env).  Set to ``False``
            when only writing inputs, or when the binary is only available
            on a remote node.

    Raises:
        ToolError: If *check_executable* is ``True`` and the executable is
            not found.
        ValueError: If the configured environment is incomplete or its
            manager unsupported.

    Example:
        >>> from molpy.config import load_config
        >>> from molpy.engine import LammpsEngine, Script
        >>>
        >>> script = Script.from_text("input", "units real\\natom_style full\\n")
        >>> config = load_config({"engine": {"lammps": {"executable": "lmp"}}})
        >>> engine = LammpsEngine(config=config, check_executable=False)
        >>> result = engine.run(script, workdir="./calc")
        >>> print(result.returncode)
        0
    """

    group: ClassVar[str] = "engine"

    def __init__(
        self,
        *,
        config: Config | None = None,
        workdir: str | Path | None = None,
        check_executable: bool = True,
    ) -> None:
        super().__init__(workdir, config=config)
        if check_executable:
            self.check_executable()

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def _get_default_extension(self) -> str:
        """File extension used when writing an unpathed script.

        Returns:
            Extension string including the leading dot (e.g. ``".lmp"``).
        """

    @abstractmethod
    def _execute(
        self,
        run_dir: Path,
        input_file: Path,
        *,
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """Run the engine subprocess on *input_file*.

        Called by :meth:`run` after the scripts have been written to
        *run_dir*. Subclasses build the command with :meth:`command`
        (environment prefix + launcher + executable + engine flags) and
        start it with :meth:`run_command`, naming the program's log file so a
        failure carries its tail.

        Args:
            run_dir: Directory the scripts were written to; the ``cwd``.
            input_file: The primary script, as written in *run_dir*.
            capture_output: Capture stdout/stderr.
            check: Raise :class:`molpy.tool.ToolError` on a non-zero exit.

        Returns:
            :class:`subprocess.CompletedProcess` with execution results.

        Raises:
            ToolError: The engine could not start, timed out, or (with
                *check*) exited non-zero.
        """

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def run(
        self,
        scripts: Script | Path | Sequence[Script | Path],
        *,
        workdir: str | Path | None = None,
        capture_output: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """Write *scripts* into the run directory and execute the engine.

        Accepts a :class:`~molpy.engine.Script`, a :class:`~pathlib.Path` to a
        script file, or a list of scripts and paths. A ``str`` is refused: it
        could be script text or a file name, so the caller says which
        (``Script.from_text(name, text)`` or ``pathlib.Path(name)``). The first script is the engine's input; the rest
        are written beside it. A script with a path is written under its file
        name, any other as ``<name><extension>``. Neither the scripts nor the
        engine are changed: every call names what it runs.

        Args:
            scripts: The script(s) to run; the first is the input.
            workdir: Working directory for this run; ``None`` is
                :attr:`workdir`, or a new temporary directory when that is
                ``None`` too.
            capture_output: Capture stdout/stderr.
            check: Raise :class:`molpy.tool.ToolError` on a non-zero exit.

        Returns:
            :class:`subprocess.CompletedProcess` with execution results.

        Raises:
            TypeError: If a script is a ``str``.
            ValueError: If *scripts* is an empty list.
            ToolError: The engine could not start, timed out, or (with
                *check*) exited non-zero.
        """
        run_dir, input_file = self._write_scripts(scripts, workdir)
        return self._execute(
            run_dir, input_file, capture_output=capture_output, check=check
        )

    def _write_scripts(
        self,
        scripts: Script | Path | Sequence[Script | Path],
        workdir: str | Path | None,
    ) -> tuple[Path, Path]:
        """Write *scripts* into the run directory, as :meth:`run` does.

        Returns:
            The run directory and the input (the first script) written in it.

        Raises:
            TypeError: If a script is a ``str``.
            ValueError: If *scripts* is an empty list.
        """
        normalised = _as_scripts(scripts)
        run_dir = self._run_directory(workdir)
        run_dir.mkdir(parents=True, exist_ok=True)

        written = [
            script.save(
                run_dir
                / (
                    script.path.name
                    if script.path is not None
                    else f"{script.name}{self._get_default_extension()}"
                )
            )
            for script in normalised
        ]
        return run_dir, written[0]

    def _run_directory(self, workdir: str | Path | None) -> Path:
        """*workdir*, else :attr:`workdir`, else a new temporary directory."""
        run_dir = Path(workdir) if workdir is not None else self.workdir
        return run_dir if run_dir is not None else Path(tempfile.mkdtemp())

    def _written(self, path: Path, *, log: Path | None = None) -> Path:
        """*path*, which the finished run must have written.

        Raises:
            ToolError: If the run exited cleanly but left *path* unwritten;
                the error carries the tail of *log*.
        """
        if not path.is_file():
            self.logger.error("output missing", output=str(path))
            raise ToolError(
                self.key,
                f"finished but did not write {path.name}"
                + (f" (log: {log})" if log is not None else ""),
                returncode=0,
                tail=tail_of(log),
            )
        return path

    def _with_final_state(self, frame: Frame, final: Frame, *, by_id: bool) -> Frame:
        """A copy of *frame* in the state *final*, the run's last structure.

        The coordinates are *final*'s, matched by atom ``id`` when *by_id*
        and *frame* carries ids (LAMMPS renumbers nothing it read), else by
        row. A periodic *frame* takes *final*'s box, which a barostat
        changed; a frame without a box stays without one. Every other column
        and block is *frame*'s; neither input is changed.

        Raises:
            ToolError: If *final* holds a different number of atoms.
        """
        final_atoms = final["atoms"]
        new = frame.copy()
        atoms = new["atoms"]
        if final_atoms.n_rows != atoms.n_rows:
            raise ToolError(
                self.key,
                f"the final structure holds {final_atoms.n_rows} atoms, the "
                f"simulated frame {atoms.n_rows}",
            )
        if by_id and "id" in atoms:
            row_of = {int(i): k for k, i in enumerate(final_atoms["id"])}
            rows = np.array([row_of[int(i)] for i in atoms["id"]], dtype=np.intp)
        elif by_id:
            rows = np.argsort(final_atoms["id"], kind="stable")
        else:
            rows = np.arange(atoms.n_rows)
        atoms["x", "y", "z"] = final_atoms["x", "y", "z"][rows]
        if frame.box is not None:
            new.box = final.box
        return new


def _as_scripts(scripts: Script | Path | Sequence[Script | Path]) -> list[Script]:
    """*scripts* as a non-empty list of :class:`Script`."""
    items: list[Script | Path] = (
        [scripts] if isinstance(scripts, (Script, Path)) else list(scripts)
    )
    if isinstance(scripts, str) or any(isinstance(item, str) for item in items):
        raise TypeError(
            "a script is a Script or a pathlib.Path, not a str (script text or a "
            "file name?): pass Script.from_text(name, text) or pathlib.Path(name)"
        )
    normalised = [
        Script.from_path(item) if isinstance(item, Path) else item for item in items
    ]
    if not normalised:
        raise ValueError("At least one script is required.")
    return normalised
