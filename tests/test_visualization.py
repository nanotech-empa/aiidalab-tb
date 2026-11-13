from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, SymLogNorm
import numpy as np
import pytest
from ase import Atoms

from aiidalab_tb.visualization import relative_weight_mask, weight_percent, CARBON_MARKER_AREA
from aiidalab_tb.wannier_widgets import wannier_display_data, plot_wannier_orbitals, plot_wannier_network
from aiidalab_tb.widgets import plot_site_values, plot_orbital


def test_peak_isovalue_selects_by_relative_weight_preserves_ties_and_input():
    weights = np.array([.60, .25, .15])
    original = weights.copy()
    mask = relative_weight_mask(weights, 75)
    np.testing.assert_array_equal(mask, [True, False, False])
    assert weight_percent(weights, mask) == pytest.approx(60)
    np.testing.assert_array_equal(weights, original)
    np.testing.assert_array_equal(relative_weight_mask([.4, .3, .3], 75), [True, True, True])
    np.testing.assert_array_equal(relative_weight_mask([1, 1e-20, 0], 0), [True, True, False])
    np.testing.assert_array_equal(relative_weight_mask([1, 1, .1], 100), [True, True, False])
    assert not relative_weight_mask(np.zeros((3, 2))).any()


@pytest.mark.parametrize("percent", [-1, 101, np.inf, np.nan])
def test_invalid_display_percent(percent):
    with pytest.raises(ValueError, match="percent"):
        relative_weight_mask([1], percent)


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


def test_wannier_isovalue_uses_global_peak_before_viewport_clipping(schematic):
    result, source, _ = schematic
    points, values, weights, active, shown, outside = wannier_display_data(
        result, np.array(source['atom_positions']), source['cell'], 0, 0, 0, 75)
    assert shown == pytest.approx(30)
    assert outside == pytest.approx(40)
    assert active.sum() == 1
    fig = plot_wannier_orbitals(result, np.array(source['atom_positions']), source['cell'], 0,
                                visible_cells=0, percent=75, orbital=1)
    assert 'Wannier 2' in fig.axes[0].get_title()
    assert 'shown weight 30.00%' in fig.axes[0].get_title()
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
    fig = plot_site_values(atoms, [.6, -.25, .15], 'Spin density', mode='spin', percent=40)
    assert len(fig.axes[0].collections[1].get_offsets()) == 2
    assert 'shown weight 85.00%' in fig.axes[0].get_title()
    colors = fig.axes[0].collections[1].get_facecolors()
    assert colors[0, 0] > colors[0, 2] and colors[1, 2] > colors[1, 0]
    plt.close(fig)
    plot_orbital(atoms, np.sqrt([.6, .25, .15]), 0, False, False, True, percent=75)
    fig = plt.gcf()
    assert len(fig.axes[0].collections[1].get_offsets()) == 1
    assert 'shown weight 60.00%' in fig.axes[0].get_title()
    plt.close(fig)
    fig = plot_site_values(atoms, [0, 0, 0], 'Zero spin', mode='spin')
    assert not len(fig.axes[0].collections[1].get_offsets())
    assert 'zero weight' in fig.axes[0].get_title()
    plt.close(fig)


def test_circle_size_scales_diameter_without_changing_sites_or_weight(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    atoms = Atoms("C3", positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    plots = []
    for size in [2, 3]:
        fig = plot_site_values(atoms, [.6, -.25, .15], "Spin", mode="spin", percent=20, circle_scale=size)
        background, circles = fig.axes[0].collections
        assert background.get_sizes()[0] == CARBON_MARKER_AREA
        assert np.sqrt(circles.get_sizes().max() / background.get_sizes()[0]) == pytest.approx(size)
        plots.append((circles.get_offsets().copy(), circles.get_sizes().copy(), fig.axes[0].get_title()))
        plt.close(fig)
    np.testing.assert_array_equal(plots[0][0], plots[1][0])
    np.testing.assert_allclose(plots[1][1] / plots[0][1], (3 / 2) ** 2)
    assert plots[0][2] == plots[1][2]
    plot_orbital(atoms, np.sqrt([.6, .25, .15]), 0, False, False, True, circle_scale=2)
    assert plt.gca().collections[1].get_sizes().max() == pytest.approx(4 * CARBON_MARKER_AREA)
    plt.close("all")


def test_wannier_and_overlay_use_same_carbon_size_reference(schematic):
    result, source, hops = schematic
    for size in [2, 3]:
        fig = plot_wannier_orbitals(result, np.array(source['atom_positions']), source['cell'], 0,
                                   visible_cells=1, orbital=0, percent=75, circle_scale=size)
        background, circles, center = fig.axes[0].collections
        assert background.get_sizes()[0] == CARBON_MARKER_AREA
        assert circles.get_sizes().max() == pytest.approx(CARBON_MARKER_AREA * size ** 2)
        plt.close(fig)
        fig = plot_wannier_network(result, hops, source, visible_cells=1, orbital=0,
                                   percent=75, circle_scale=size)
        assert fig.axes[0].collections[0].get_sizes()[0] == CARBON_MARKER_AREA
        circles = next(c for c in fig.axes[0].collections
                       if not isinstance(c, LineCollection) and c.get_array() is not None)
        assert circles.get_sizes().max() == pytest.approx(CARBON_MARKER_AREA * size ** 2)
        plt.close(fig)


@pytest.mark.parametrize("orbital", [None, 0])
def test_collinear_wannier_panels_are_legible_without_moving_data(schematic, orbital):
    result, source, _ = schematic
    original_coefficients = result.coefficients.copy()
    figure = plot_wannier_orbitals(
        result, np.array(source["atom_positions"]), source["cell"], 0,
        visible_cells=1, percent=0, orbital=orbital,
    )
    try:
        figure.canvas.draw()
        count = 2 if orbital is None else 1
        renderer = figure.canvas.get_renderer()
        for axis in figure.axes[:count]:
            # A collinear molecule must not collapse to a strip narrower than
            # its own tick/axis text. Compare with the actual rendered font.
            font_pixels = axis.title.get_fontsize() * figure.dpi / 72
            assert axis.get_window_extent(renderer).height >= 6 * font_pixels
            title = axis.title.get_window_extent(renderer)
            assert title.x0 >= axis.get_window_extent(renderer).x0 - 2
            assert title.x1 <= axis.get_window_extent(renderer).x1 + 2
            # The display padding must leave physical points and phases intact.
            np.testing.assert_array_equal(
                axis.collections[1].get_offsets(), [[0, 0], [1, 0], [3, 0], [4, 0]],
            )
            assert axis.collections[1].norm.vmin == -np.pi
            assert axis.collections[1].norm.vmax == np.pi
        np.testing.assert_array_equal(result.coefficients, original_coefficients)
    finally:
        plt.close(figure)
