"""Diagnostic views of the exact neighbor lists used by the TB builder."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from .model import project_positions_to_2d


SHELL_COLORS = ("tab:red", "tab:blue", "tab:green", "tab:purple", "tab:orange", "tab:brown")


def neighbor_segments(tb, shells=None):
    """Return selected 3D bonds touching the home cell and their image sites."""
    selected = set(tb.t_shell if shells is None else shells)
    segments = {}
    image_sites = {}
    for shell in sorted(tb.t_shell):
        if shell not in selected:
            continue
        shell_segments = []
        for i, j, translation, _ in tb.bonds_by_shell.get(shell, []):
            translation = np.asarray(translation, dtype=int)
            shift = translation @ tb.cell
            shell_segments.append([tb.pos[i], tb.pos[j] + shift])
            if np.any(translation):
                # Show both ends of a boundary bond at the home cell.
                shell_segments.append([tb.pos[i] - shift, tb.pos[j]])
                image_sites[(j, tuple(translation))] = tb.pos[j] + shift
                image_sites[(i, tuple(-translation))] = tb.pos[i] - shift
        segments[shell] = np.asarray(shell_segments, dtype=float).reshape(-1, 2, 3)
    images = np.asarray(list(image_sites.values()), dtype=float).reshape(-1, 3)
    return segments, images


def neighbor_summary(tb):
    """Report shell membership without recalculating or modifying the bonds."""
    rows = [
        "Only carbon atoms enter the model. Grey circles are periodic images. "
        "Boundary bonds are drawn at both ends of the home cell; the table counts "
        "each bond once per cell. Distances are measured in 3D.",
        "",
        "| Shell | t (eV) | Shell distance (Å) | Bond distances (Å) | Bonds/cell | Neighbors/C (min–max) |",
        "| --- | ---: | ---: | --- | ---: | --- |",
    ]
    for shell, hopping in sorted(tb.t_shell.items()):
        bonds = tb.bonds_by_shell.get(shell, [])
        distances = [bond[3] for bond in bonds]
        coordination = np.zeros(tb.n, dtype=int)
        for i, j, _, _ in bonds:
            coordination[i] += 1
            coordination[j] += 1
        reference = f"{tb.shell_distances[shell - 1]:.4f}" if shell <= len(tb.shell_distances) else "—"
        extent = f"{min(distances):.4f}–{max(distances):.4f}" if distances else "—"
        active = " (off)" if hopping == 0 else ""
        rows.append(
            f"| {shell} | {hopping:g}{active} | {reference} | {extent} | {len(bonds)} | "
            f"{coordination.min()}–{coordination.max()} |"
        )
    if any(hopping == 0 for hopping in tb.t_shell.values()):
        rows.extend(["", "Shells with t = 0 are shown for inspection; they contribute no hopping."])
    return "\n".join(rows)


def plot_neighbors(tb, shells=None):
    """Plot selected shells while keeping the projection and view limits fixed."""
    segments, images = neighbor_segments(tb, shells=shells)
    _, all_images = neighbor_segments(tb)
    all_positions = np.vstack([tb.pos, all_images])
    _, axes = project_positions_to_2d(all_positions)
    fig, ax = plt.subplots(figsize=(9, 7))
    legend = []
    for shell, hopping in sorted(tb.t_shell.items()):
        if shell not in segments:
            continue
        color = SHELL_COLORS[(shell - 1) % len(SHELL_COLORS)]
        lines = LineCollection(
            segments[shell][:, :, axes],
            colors=[color],
            linewidths=1.1,
            alpha=0.8,
            zorder=2 + 1.0 / shell,
        )
        lines.set_gid(f"neighbor-shell-{shell}")
        ax.add_collection(lines)
        ordinal = {1: "1st", 2: "2nd", 3: "3rd"}.get(shell, f"{shell}th")
        active = "; off" if hopping == 0 else ""
        legend.append(Line2D([], [], color=color, label=f"{ordinal}: t{shell} = {hopping:g} eV{active}"))

    if len(images):
        image_scatter = ax.scatter(
            images[:, axes[0]], images[:, axes[1]], s=46,
            facecolors="#dddddd", edgecolors="#999999", linewidths=0.9,
            zorder=3, label="Periodic image",
        )
        image_scatter.set_gid("periodic-images")
        legend.append(image_scatter)
    atoms_scatter = ax.scatter(
        tb.pos[:, axes[0]], tb.pos[:, axes[1]], s=46,
        facecolors="white", edgecolors="#222222", linewidths=1.0,
        zorder=4, label="Carbon in home cell",
    )
    atoms_scatter.set_gid("home-cell-carbons")
    legend.append(atoms_scatter)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"{'xyz'[axes[0]]} (Å)")
    ax.set_ylabel(f"{'xyz'[axes[1]]} (Å)")
    ax.set_title("Tight-binding neighbor shells")
    ax.update_datalim(all_positions[:, axes])
    ax.margins(0.08)
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout()
    return fig
