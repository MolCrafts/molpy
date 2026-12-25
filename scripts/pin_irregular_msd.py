"""Generate offline elapsed-time MSD references with MDAnalysis 2.11.0."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.analysis.msd import EinsteinMSD
from MDAnalysis.coordinates.memory import MemoryReader


def main() -> None:
    """Save selected coordinates, recorded times, reference curves and pair counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(157)
    arrays = {"version": mda.__version__}
    for name, indices in (
        ("small", np.array([2, 3, 4, 6, 9])),
        ("long", rng.integers(1, 4, size=1000).cumsum()),
    ):
        steps = rng.integers(-2, 3, size=(indices[-1] + 1, 8, 3))
        positions = steps.cumsum(axis=0) / 4.0
        universe = mda.Universe.empty(positions.shape[1])
        universe.load_new(positions, format=MemoryReader, dt=0.5)
        # analysis/msd.py, EinsteinMSD._conclude_non_linear groups exact
        # differences of the times recorded by AnalysisBase._compute.
        analysis = EinsteinMSD(universe, fft=False, non_linear=True).run(frames=indices)
        np.testing.assert_array_equal(analysis.times, indices * 0.5)
        np.testing.assert_array_equal(analysis.frames, indices)
        counts = Counter(b - a for a, b in combinations(analysis.times, 2))
        counts[0.0] = len(indices)
        result = analysis.results
        np.testing.assert_array_equal(sorted(counts), result.delta_t_values)
        arrays[f"{name}_positions"] = positions[indices]
        arrays[f"{name}_times"] = analysis.times
        arrays[f"{name}_lag_times"] = result.delta_t_values
        arrays[f"{name}_counts"] = [counts[h] for h in result.delta_t_values]
        arrays[f"{name}_mean"] = result.timeseries
        arrays[f"{name}_per_item"] = result.msds_by_particle
    np.savez(args.output, **arrays)


if __name__ == "__main__":
    main()
