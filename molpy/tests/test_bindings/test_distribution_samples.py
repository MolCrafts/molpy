"""Raw internal coordinates and closed histogram edges."""

import numpy as np
import pytest

import molpy as mp


def test_trans_sample_at_endpoint():
    c = mp.compute
    p = np.array([[0.0, 1, 0], [0, 0, 0], [1, 0, 0], [1, -1, 0]])
    samples = c.DistributionFunction("dihedral", n_bins=2).samples(
        positions=p, tuples=np.arange(4, dtype=np.uintp)[None, :]
    )
    assert abs(samples[0]) == pytest.approx(np.pi)
    hist = c.Histogram.from_samples(c.Axis(0, np.pi, 2), abs(samples))
    np.testing.assert_array_equal(hist.probabilities, [0, 1])


def test_smoothed_minimum_is_in_original_bins():
    rdf = np.array([0.0, 1, 8, 2, 1, 0, 1, 2, 3])
    assert mp.compute.RdfResult.first_minimum(rdf, 1) == 5
    with pytest.raises(ValueError):
        mp.compute.RdfResult.first_minimum(rdf, 5)
