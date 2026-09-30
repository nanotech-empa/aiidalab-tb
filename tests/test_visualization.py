from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, SymLogNorm
import numpy as np
import pytest
from ase import Atoms

from aiidalab_tb.visualization import cumulative_weight_mask, weight_percent
from aiidalab_tb.wannier_widgets import wannier_display_data, plot_wannier_orbitals, plot_wannier_network
from aiidalab_tb.widgets import plot_site_values, plot_orbital


def test_cumulative_selection_reaches_target_preserves_ties_and_input():
    weights = np.array([.60, .25, .15])
    original = weights.copy()
    mask = cumulative_weight_mask(weights, 75)
    np.testing.assert_array_equal(mask, [True, True, False])
    assert weight_percent(weights, mask) == pytest.approx(85)
    np.testing.assert_array_equal(weights, original)
    np.testing.assert_array_equal(cumulative_weight_mask([.4, .3, .3], 60), [True, True, True])
    np.testing.assert_array_equal(cumulative_weight_mask([1, 1e-20, 0], 100), [True, True, False])
    assert not cumulative_weight_mask(np.zeros((3, 2))).any()


@pytest.mark.parametrize("percent", [0, -1, 101, np.inf, np.nan])
def test_invalid_display_percent(percent):
    with pytest.raises(ValueError, match="percent"):
        cumulative_weight_mask([1], percent)


@pytest.fixture
def schematic():
    weights = np.array([[.3, .2], [.4, .1], [0, 0]])
    coefficients = np.stack([np.sqrt(weights), np.sqrt(weights[:, ::-1]) * -1], axis=1).astype(complex)
    result = SimpleNamespace(translations=np.array([0, 1, -1]),
                             coefficients=coefficients, centers=np.array([[0., 0, 0], [1., 0, 0]]))
    source = dict(atom_positions=[[0., 0, 0], [1., 0, 0]], cell=np.diag([3., 10, 10]),
                  periodic_axis=0, first_neighbor_bonds=[(0, 1, [0, 0, 0])])
    hops = np.zeros((3, 2, 2), complex)
    hops[0, 0, 1] = hops[0, 1, 0] = -.3
    hops[1, 0, 0] = hops[2, 0, 0] = .003
    return result, source, hops


def test_wannier_selection_uses_full_norm_before_viewport_clipping(schematic):
    result, source, _ = schematic
    points, values, weights, active, shown, outside = wannier_display_data(
        result, np.array(source['atom_positions']), source['cell'], 0, 0, 0, 75)
    assert shown == pytest.approx(50)
    assert outside == pytest.approx(40)
    assert active.sum() == 2
    fig = plot_wannier_orbitals(result, np.array(source['atom_positions']), source['cell'], 0,
                                visible_cells=0, percent=75, orbital=1)
    assert 'Wannier 2' in fig.axes[0].get_title()
    assert 'shown 50.00%' in fig.axes[0].get_title()
    assert 'outside view' in fig.axes[0].get_title()
    plt.close(fig)


@pytest.mark.parametrize("complex_hops", [False, True])
def test_log_hopping_colors_preserve_numeric_values(schematic, complex_hops):
    result, source, hops = schematic
    if complex_hops:
        hops[1, 0, 0] *= 1j
        hops[2] = hops[1].conj().T
    original = hops.copy()
    fig = plot_wannier_network(result, hops, source, visible_cells=1, logarithmic=True)
    collection = next(c for c in fig.axes[0].collections if isinstance(c, LineCollection))
    assert isinstance(collection.norm, LogNorm if complex_hops else SymLogNorm)
    if not complex_hops:
        assert collection.norm(-.003) < collection.norm(0) < collection.norm(.003)
    assert np.all(np.isfinite(collection.norm(collection.get_array())))
    np.testing.assert_array_equal(hops, original)
    plt.close(fig)
    fig = plot_wannier_network(result, np.zeros_like(hops), source, logarithmic=True)
    assert not any(isinstance(c, LineCollection) for c in fig.axes[0].collections)
    plt.close(fig)


def test_spin_uses_absolute_moment_and_orbital_uses_probability(monkeypatch):
    monkeypatch.setattr(plt, 'show', lambda: None)
    atoms = Atoms('C3', positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    fig = plot_site_values(atoms, [.6, -.25, .15], 'Spin density', mode='spin', percent=75)
    assert len(fig.axes[0].collections[1].get_offsets()) == 2
    assert 'shown 85.00%' in fig.axes[0].get_title()
    colors = fig.axes[0].collections[1].get_facecolors()
    assert colors[0, 0] > colors[0, 2] and colors[1, 2] > colors[1, 0]
    plt.close(fig)
    plot_orbital(atoms, np.sqrt([.6, .25, .15]), 0, False, False, True, percent=75)
    fig = plt.gcf()
    assert len(fig.axes[0].collections[1].get_offsets()) == 2
    assert 'shown 85.00%' in fig.axes[0].get_title()
    plt.close(fig)
    fig = plot_site_values(atoms, [0, 0, 0], 'Zero spin', mode='spin')
    assert not len(fig.axes[0].collections[1].get_offsets())
    assert 'zero weight' in fig.axes[0].get_title()
    plt.close(fig)
