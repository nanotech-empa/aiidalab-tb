import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.build import graphene
from matplotlib.colors import to_rgba

from aiidalab_tb.model import NanoGrapheneTB
from aiidalab_tb.neighbors import neighbor_segments, neighbor_summary, plot_neighbors


def ring_builder():
    angles = np.arange(6) * np.pi / 3
    carbon_positions = np.column_stack([1.42 * np.cos(angles), 1.42 * np.sin(angles), np.zeros(6)])
    atoms = Atoms("C6H", positions=np.vstack([carbon_positions, [0, 0, 5]]))
    tb = NanoGrapheneTB(atoms)
    tb.set_hoppings([-2.7, 0, -0.27])
    return tb


def test_hexagon_shells_zero_hopping_and_carbon_filtering():
    tb = ring_builder()
    segments, images = neighbor_segments(tb)
    np.testing.assert_allclose(tb.shell_distances, [1.42, np.sqrt(3) * 1.42, 2 * 1.42])
    assert tb.n == 6
    assert {shell: len(lines) for shell, lines in segments.items()} == {1: 6, 2: 6, 3: 3}
    assert images.shape == (0, 3)
    for shell, lines in segments.items():
        np.testing.assert_allclose(np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1), tb.shell_distances[shell - 1])
    assert "0 (off)" in neighbor_summary(tb)
    assert "contribute no hopping" in neighbor_summary(tb)


def test_periodic_self_bond_shows_both_image_neighbors():
    tb = NanoGrapheneTB(Atoms("C", positions=[[0, 0, 0]], cell=[1.42, 10, 10], pbc=[True, False, False]))
    tb.set_hoppings([-2.7])
    segments, images = neighbor_segments(tb)
    assert len(tb.bonds_by_shell[1]) == 1
    assert segments[1].shape == (2, 2, 3)
    np.testing.assert_allclose(np.sort(images[:, 0]), [-1.42, 1.42])
    np.testing.assert_allclose(np.linalg.norm(segments[1][:, 1] - segments[1][:, 0], axis=1), [1.42, 1.42])
    assert "| 1 | 2–2 |" in neighbor_summary(tb)


def test_periodic_graphene_coordination_and_image_bond_lengths():
    atoms = graphene(a=1.42 * np.sqrt(3), vacuum=5.0).repeat((3, 3, 1))
    tb = NanoGrapheneTB(atoms)
    tb.set_hoppings([-2.7, 0, -0.27])
    segments, images = neighbor_segments(tb)
    assert len(images) > 0
    for shell, expected_neighbors in [(1, 3), (2, 6), (3, 3)]:
        coordination = np.zeros(tb.n, dtype=int)
        for i, j, _, _ in tb.bonds_by_shell[shell]:
            coordination[i] += 1
            coordination[j] += 1
        np.testing.assert_array_equal(coordination, expected_neighbors)
        lines = segments[shell]
        np.testing.assert_allclose(np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1), tb.shell_distances[shell - 1])


def test_neighbor_plot_has_shell_colors_and_only_carbon_circles():
    fig = plot_neighbors(ring_builder())
    try:
        artists = {artist.get_gid(): artist for artist in fig.axes[0].collections}
        for shell, color in [(1, "tab:red"), (2, "tab:blue"), (3, "tab:green")]:
            np.testing.assert_allclose(artists[f"neighbor-shell-{shell}"].get_colors()[0], to_rgba(color, alpha=0.8))
        assert len(artists["home-cell-carbons"].get_offsets()) == 6
        assert fig.axes[0].get_aspect() == 1.0
    finally:
        plt.close(fig)
