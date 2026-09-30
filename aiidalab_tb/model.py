from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from ase import Atoms


@dataclass
class MeanFieldResult:
    evals: np.ndarray
    evecs: np.ndarray
    n_up: np.ndarray
    n_dn: np.ndarray
    spin_density: np.ndarray
    charge_density: np.ndarray
    converged: bool
    n_iter: int
    total_energy_proxy: float
    density_change: float = float("nan")
    tolerance: float = 1e-8


class NanoGrapheneTB:
    """Pi-only tight-binding model builder for carbon nanostructures."""

    def __init__(
        self,
        atoms: Atoms,
        periodic_dirs: Optional[Sequence[int]] = None,
        shell_tol: float = 0.12,
        distance_tol: float = 0.08,
        r_max: int = 1,
    ):
        self.atoms = atoms.copy()
        self.shell_tol = float(shell_tol)
        self.distance_tol = float(distance_tol)
        self.r_max = int(r_max)

        self.c_indices = [
            i for i, symbol in enumerate(atoms.get_chemical_symbols()) if symbol == "C"
        ]
        if not self.c_indices:
            raise ValueError("No carbon atoms found in input geometry.")

        self.pos = atoms.get_positions()[self.c_indices]
        self.n = len(self.c_indices)
        self.cell = np.array(atoms.cell.array, dtype=float)
        self.pbc = np.array(atoms.pbc, dtype=bool)

        if periodic_dirs is None:
            periodic_dirs = [i for i, flag in enumerate(self.pbc) if flag]
        self.periodic_dirs = list(periodic_dirs)
        self.periodic = bool(self.periodic_dirs)

        self.t_shell: Dict[int, float] = {}
        self.onsite_base = np.zeros(self.n, dtype=float)
        self.onsite_override = np.zeros(self.n, dtype=float)
        self.hopping_pair_override: Dict[Tuple[int, int, Tuple[int, ...]], complex] = {}
        self.shell_distances: List[float] = []
        self.bonds_by_shell: Dict[int, List[Tuple[int, int, Tuple[int, ...], float]]] = {}

    def _distance_periodic(self, i: int, j: int, r_vec: Sequence[int]) -> float:
        shift = np.zeros(3)
        for axis, repeat in enumerate(r_vec):
            shift += repeat * self.cell[axis]
        return float(np.linalg.norm((self.pos[j] + shift) - self.pos[i]))

    def _translation_ranges(self):
        return [
            range(-self.r_max, self.r_max + 1) if axis in self.periodic_dirs else [0]
            for axis in range(3)
        ]

    def identify_shells(self, max_shell: int = 3) -> List[float]:
        distances = []

        if self.periodic:
            ranges = self._translation_ranges()
            for i in range(self.n):
                for j in range(self.n):
                    for rx in ranges[0]:
                        for ry in ranges[1]:
                            for rz in ranges[2]:
                                if i == j and rx == ry == rz == 0:
                                    continue
                                d = self._distance_periodic(i, j, (rx, ry, rz))
                                if d > 1e-8:
                                    distances.append(d)
        else:
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    d = np.linalg.norm(self.pos[j] - self.pos[i])
                    if d > 1e-8:
                        distances.append(float(d))

        shells = []
        for d in sorted(distances):
            if not shells or abs(d - shells[-1]) > self.shell_tol:
                shells.append(d)
            if len(shells) >= max_shell:
                break

        self.shell_distances = shells
        return shells

    @staticmethod
    def _canonical_bond_key(i: int, j: int, r_vec: Sequence[int]):
        r_tuple = tuple(r_vec)
        key1 = (i, j, r_tuple)
        key2 = (j, i, tuple(-x for x in r_tuple))
        return min(key1, key2)

    def build_bond_lists(self, max_shell: int = 3):
        if not self.shell_distances:
            self.identify_shells(max_shell=max_shell)

        self.bonds_by_shell = {shell: [] for shell in range(1, max_shell + 1)}

        if self.periodic:
            ranges = self._translation_ranges()
            seen = set()
            for i in range(self.n):
                for j in range(self.n):
                    for rx in ranges[0]:
                        for ry in ranges[1]:
                            for rz in ranges[2]:
                                if i == j and rx == ry == rz == 0:
                                    continue
                                r_vec = (rx, ry, rz)
                                d = self._distance_periodic(i, j, r_vec)
                                for shell_id, ds in enumerate(
                                    self.shell_distances, start=1
                                ):
                                    if shell_id > max_shell:
                                        break
                                    if abs(d - ds) <= self.distance_tol:
                                        key = self._canonical_bond_key(i, j, r_vec)
                                        if key not in seen:
                                            seen.add(key)
                                            self.bonds_by_shell[shell_id].append(
                                                (i, j, r_vec, d)
                                            )
                                        break
        else:
            for i in range(self.n):
                for j in range(i + 1, self.n):
                    d = float(np.linalg.norm(self.pos[j] - self.pos[i]))
                    for shell_id, ds in enumerate(self.shell_distances, start=1):
                        if shell_id > max_shell:
                            break
                        if abs(d - ds) <= self.distance_tol:
                            self.bonds_by_shell[shell_id].append(
                                (i, j, (0, 0, 0), d)
                            )
                            break

        return self.bonds_by_shell

    def set_hoppings(self, hoppings: Sequence[Optional[float]]):
        cleaned = [None if hopping is None else float(hopping) for hopping in hoppings]
        self.t_shell = {
            index + 1: hopping
            for index, hopping in enumerate(cleaned)
            if hopping is not None
        }
        if not self.t_shell:
            raise ValueError("Provide at least one hopping value.")

        max_shell = max(self.t_shell)
        self.identify_shells(max_shell=max_shell)
        self.build_bond_lists(max_shell=max_shell)

    def add_onsite_override(self, atom_list: Sequence[int], delta: float):
        for atom_index in atom_list:
            self.onsite_override[atom_index] += delta

    def set_onsite_values(self, onsite_values: Dict[int, float], absolute: bool = True):
        for atom_index, value in onsite_values.items():
            if absolute:
                self.onsite_base[atom_index] = float(value)
            else:
                self.onsite_override[atom_index] += float(value)

    def add_hopping_override_pair(
        self,
        i: int,
        j: int,
        value: complex,
        r_vec: Optional[Sequence[int]] = None,
    ):
        if r_vec is None:
            r_vec = (0, 0, 0)
        self.hopping_pair_override[(i, j, tuple(r_vec))] = complex(value)

    def _make_lattice(self):
        try:
            from pythtb import Lattice
        except ImportError as exc:
            raise ImportError(
                "The pythtb package is required to build and solve TB models."
            ) from exc

        if self.periodic:
            lat_vecs = np.array(self.cell, dtype=float)
            if np.linalg.matrix_rank(lat_vecs.T) < 3:
                raise ValueError("Rank-deficient lattice vectors for periodic model.")
            orb_vecs = np.linalg.solve(lat_vecs.T, self.pos.T).T
            return Lattice(
                lat_vecs=lat_vecs,
                orb_vecs=orb_vecs,
                periodic_dirs=self.periodic_dirs,
            )

        return Lattice(
            lat_vecs=np.eye(3, dtype=float),
            orb_vecs=self.pos.copy(),
            periodic_dirs=[],
        )

    def _effective_onsite(self):
        return self.onsite_base + self.onsite_override

    def build_model(self, spinful: bool = False, n_up=None, n_dn=None, U: float = 0.0):
        try:
            from pythtb import TBModel
        except ImportError as exc:
            raise ImportError(
                "The pythtb package is required to build and solve TB models."
            ) from exc

        tb = TBModel(lattice=self._make_lattice(), spinful=spinful)
        eps = self._effective_onsite()

        if spinful:
            if n_up is None:
                n_up = 0.5 * np.ones(self.n)
            if n_dn is None:
                n_dn = 0.5 * np.ones(self.n)
            onsite = []
            for i in range(self.n):
                eps_up = eps[i] + U * n_dn[i]
                eps_dn = eps[i] + U * n_up[i]
                onsite.append([0.5 * (eps_up + eps_dn), 0.0, 0.0, 0.5 * (eps_up - eps_dn)])
            tb.set_onsite(onsite)
        else:
            tb.set_onsite(list(eps))

        for shell, bonds in self.bonds_by_shell.items():
            hopping = self.t_shell.get(shell)
            if hopping is None:
                continue
            for i, j, r_vec, _distance in bonds:
                hij = self.hopping_pair_override.get((i, j, tuple(r_vec)), hopping)
                tb.set_hop(hij, i, j, list(r_vec) if self.periodic else None)

        for (i, j, r_vec), hij in self.hopping_pair_override.items():
            tb.set_hop(hij, i, j, list(r_vec) if self.periodic else None, mode="reset")

        return tb

    def _solve_single(self, tb, k_vec=None, spinful: bool = False):
        if self.periodic:
            if k_vec is None:
                raise ValueError("For a periodic model provide k_vec.")
            evals, evecs = tb.solve_ham(
                k_pts=[k_vec],
                return_eigvecs=True,
                flatten_spin_axis=not spinful,
            )
            evals = np.array(evals)
            evecs = np.array(evecs)
            if evals.ndim > 1:
                evals = evals[0]
            if evecs.ndim > (3 if spinful else 2):
                evecs = evecs[0]
            return evals, evecs

        evals, evecs = tb.solve_ham(return_eigvecs=True, flatten_spin_axis=not spinful)
        return np.array(evals), np.array(evecs)

    def _occupations_from_evecs(self, evecs, occupations):
        psi = np.array(evecs)
        if psi.ndim == 2:
            psi = psi.reshape(psi.shape[0], self.n, 2)

        n_up = np.zeros(self.n)
        n_dn = np.zeros(self.n)
        for state_index, occupation in enumerate(occupations):
            n_up += occupation * np.abs(psi[state_index, :, 0]) ** 2
            n_dn += occupation * np.abs(psi[state_index, :, 1]) ** 2
        return n_up, n_dn

    @staticmethod
    def _state_occupations(evals, n_electrons: float):
        idx = np.argsort(evals)
        occ = np.zeros_like(evals, dtype=float)
        n_full = int(np.floor(n_electrons))
        frac = n_electrons - n_full
        occ[idx[:n_full]] = 1.0
        if n_full < len(evals):
            occ[idx[n_full]] = frac
        return occ

    def solve_hubbard_mean_field(
        self,
        U: float,
        filling: str | float = "half",
        k_vec: Optional[Sequence[float]] = None,
        max_iter: int = 200,
        tol: float = 1e-8,
        mixing: float = 0.3,
        init_spin: str = "afm_random",
        seed: int = 123,
        progress_callback: Optional[Callable[[int, float], None]] = None,
    ) -> MeanFieldResult:
        """Solve SCF, optionally reporting (iteration, maximum mixed Δn)."""
        validate_scf_tolerance(tol)
        if filling == "half":
            n_electrons = float(self.n)
        else:
            n_electrons = float(filling)

        n_up, n_dn = initial_spin_density(self.n, init_spin=init_spin, seed=seed)
        converged = False
        evals = None
        evecs = None

        for iteration in range(1, max_iter + 1):
            tb = self.build_model(spinful=True, n_up=n_up, n_dn=n_dn, U=U)
            evals, evecs = self._solve_single(tb, k_vec=k_vec, spinful=True)
            occupations = self._state_occupations(evals, n_electrons=n_electrons)
            new_up, new_dn = self._occupations_from_evecs(evecs, occupations)

            n_up_next = mixing * new_up + (1.0 - mixing) * n_up
            n_dn_next = mixing * new_dn + (1.0 - mixing) * n_dn
            error = max(
                np.max(np.abs(n_up_next - n_up)),
                np.max(np.abs(n_dn_next - n_dn)),
            )
            n_up, n_dn = n_up_next, n_dn_next
            if progress_callback is not None:
                progress_callback(iteration, float(error))
            if error < tol:
                converged = True
                break

        spin_density = n_up - n_dn
        charge_density = n_up + n_dn
        occupied = int(round(n_electrons))
        total_energy_proxy = float(np.sum(np.sort(evals)[:occupied])) - float(
            U * np.sum(n_up * n_dn)
        )

        return MeanFieldResult(
            evals=np.array(evals),
            evecs=np.array(evecs),
            n_up=n_up,
            n_dn=n_dn,
            spin_density=spin_density,
            charge_density=charge_density,
            converged=converged,
            n_iter=iteration,
            total_energy_proxy=total_energy_proxy,
            density_change=float(error),
            tolerance=float(tol),
        )


def validate_scf_tolerance(tol: float):
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("SCF convergence threshold must be a positive, finite number.")


def initial_spin_density(n_sites: int, init_spin: str = "afm_random", seed: int = 123):
    if init_spin == "afm_random":
        rng = np.random.default_rng(seed)
        moment = 0.05 * rng.standard_normal(n_sites)
        return 0.5 + moment, 0.5 - moment
    if init_spin == "fm":
        return 0.55 * np.ones(n_sites), 0.45 * np.ones(n_sites)
    return 0.5 * np.ones(n_sites), 0.5 * np.ones(n_sites)


def parse_hoppings(text: str) -> List[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("Enter at least one hopping value.")
    return values


def parse_optional_float(text: str) -> Optional[float]:
    stripped = text.strip()
    if stripped == "":
        return None
    return float(stripped)


def parse_k_path_1d(path_text: str) -> Tuple[List[str], np.ndarray]:
    labels = [label.strip().upper() for label in path_text.split() if label.strip()]
    if len(labels) < 2:
        raise ValueError("Provide at least two special points, e.g. 'G X G'.")

    allowed = {"G": 0.0, "GAMMA": 0.0, "X": 0.5}
    k_nodes = []
    normalized = []
    for label in labels:
        if label not in allowed:
            raise ValueError(f"Invalid 1D special point '{label}'. Allowed: G, X")
        normalized.append("G" if label == "GAMMA" else label)
        k_nodes.append([allowed[label]])
    return normalized, np.array(k_nodes, dtype=float)


def interpolate_kpath(nodes: np.ndarray, n_total: int):
    """Sample exactly n_total points, including each path node once."""
    nodes = np.asarray(nodes, dtype=float)
    if len(nodes) < 2:
        raise ValueError("Need at least two k-path nodes.")
    if n_total < len(nodes):
        raise ValueError(f"Need at least {len(nodes)} k points to include every path node.")

    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    n_segments = len(lengths)
    # Reserve one interval per segment, then distribute the rest by length.
    remaining = int(n_total) - 1 - n_segments
    weights = lengths / lengths.sum() if lengths.sum() > 0 else np.ones(n_segments) / n_segments
    shares = remaining * weights
    extra = np.floor(shares).astype(int)
    order = np.argsort(-(shares - extra), kind="stable")
    extra[order[:remaining - extra.sum()]] += 1
    intervals = 1 + extra

    segments = [
        np.linspace(start, end, int(count) + 1)[:-1]
        for start, end, count in zip(nodes[:-1], nodes[1:], intervals)
    ]
    kpts = np.concatenate([*segments, nodes[-1:]], axis=0)
    kdist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(kpts, axis=0), axis=1))]
    knode = kdist[np.r_[0, np.cumsum(intervals)]]
    return kpts, kdist, knode


def build_k_mesh(dim_k: int, nk1: int, nk2: Optional[int] = None) -> np.ndarray:
    if dim_k == 1:
        return np.linspace(-0.5, 0.5, nk1, endpoint=False).reshape(-1, 1)
    raise ValueError("Periodic mean-field is currently implemented only for 1D systems.")


def spin_balanced_occupations(evals_all, evecs_all, n_electrons_per_cell: float):
    evals_all = np.asarray(evals_all, dtype=float)
    evecs_all = np.asarray(evecs_all)
    nk_tot = evals_all.shape[0]
    occ = np.zeros_like(evals_all, dtype=float)
    spin_up_weight = np.sum(np.abs(evecs_all[..., 0]) ** 2, axis=2)

    for prefer_up in (True, False):
        if prefer_up:
            state_indices = np.argwhere(spin_up_weight >= 0.5)
        else:
            state_indices = np.argwhere(spin_up_weight < 0.5)

        target = 0.5 * n_electrons_per_cell * nk_tot
        if len(state_indices) == 0:
            raise ValueError("Could not separate spin channels in spinful eigenvectors.")

        channel_evals = np.array([evals_all[tuple(index)] for index in state_indices])
        order = np.argsort(channel_evals)
        n_full = int(np.floor(target))
        frac = target - n_full

        for state in order[:n_full]:
            occ[tuple(state_indices[state])] = 1.0
        if n_full < len(order):
            occ[tuple(state_indices[order[n_full]])] = frac

    return occ


def solve_hubbard_mean_field_periodic(
    tb_builder: NanoGrapheneTB,
    U: float,
    nk1: int = 81,
    nk2: Optional[int] = None,
    filling: str | float = "half",
    max_iter: int = 200,
    tol: float = 1e-8,
    mixing: float = 0.3,
    init_spin: str = "afm_random",
    seed: int = 123,
    progress_callback: Optional[Callable[[int, float], None]] = None,
) -> MeanFieldResult:
    """Solve periodic SCF, optionally reporting (iteration, maximum mixed Δn)."""
    validate_scf_tolerance(tol)
    dim_k = len(tb_builder.periodic_dirs)
    if dim_k != 1:
        raise ValueError("Periodic mean-field is currently implemented only for 1D systems.")

    if filling == "half":
        n_electrons_per_cell = float(tb_builder.n)
    else:
        n_electrons_per_cell = float(filling)

    n_up, n_dn = initial_spin_density(tb_builder.n, init_spin=init_spin, seed=seed)
    k_mesh = build_k_mesh(dim_k, nk1=nk1, nk2=nk2)
    nk_tot = len(k_mesh)
    converged = False
    last_evals_all = None
    last_evecs_all = None
    occ_flat = None
    flat_evals = None

    for iteration in range(1, max_iter + 1):
        tb = tb_builder.build_model(spinful=True, n_up=n_up, n_dn=n_dn, U=U)
        evals_all = []
        evecs_all = []

        for kpt in k_mesh:
            evals_k, evecs_k = tb.solve_ham(
                k_pts=[kpt],
                return_eigvecs=True,
                flatten_spin_axis=False,
            )
            evals_k = np.array(evals_k)
            evecs_k = np.array(evecs_k)
            if evals_k.ndim > 1:
                evals_k = evals_k[0]
            if evecs_k.ndim > 3:
                evecs_k = evecs_k[0]
            evals_all.append(evals_k)
            evecs_all.append(evecs_k)

        evals_all = np.array(evals_all)
        evecs_all = np.array(evecs_all)
        flat_evals = evals_all.reshape(-1)
        occ = spin_balanced_occupations(
            evals_all,
            evecs_all,
            n_electrons_per_cell=n_electrons_per_cell,
        )
        occ_flat = occ.reshape(-1)

        new_up = np.zeros(tb_builder.n)
        new_dn = np.zeros(tb_builder.n)
        for ik in range(nk_tot):
            for state_index in range(evecs_all.shape[1]):
                psi_ud = evecs_all[ik, state_index]
                new_up += occ[ik, state_index] * np.abs(psi_ud[:, 0]) ** 2
                new_dn += occ[ik, state_index] * np.abs(psi_ud[:, 1]) ** 2
        new_up /= nk_tot
        new_dn /= nk_tot

        n_up_next = mixing * new_up + (1.0 - mixing) * n_up
        n_dn_next = mixing * new_dn + (1.0 - mixing) * n_dn
        error = max(
            np.max(np.abs(n_up_next - n_up)),
            np.max(np.abs(n_dn_next - n_dn)),
        )
        n_up, n_dn = n_up_next, n_dn_next
        last_evals_all = evals_all
        last_evecs_all = evecs_all
        if progress_callback is not None:
            progress_callback(iteration, float(error))
        if error < tol:
            converged = True
            break

    spin_density = n_up - n_dn
    charge_density = n_up + n_dn
    total_energy_proxy = float(
        np.sum(occ_flat * flat_evals) / nk_tot - U * np.sum(n_up * n_dn)
    )

    return MeanFieldResult(
        evals=last_evals_all,
        evecs=last_evecs_all,
        n_up=n_up,
        n_dn=n_dn,
        spin_density=spin_density,
        charge_density=charge_density,
        converged=converged,
        n_iter=iteration,
        total_energy_proxy=total_energy_proxy,
        density_change=float(error),
        tolerance=float(tol),
    )


def build_reduced_path(
    tb_builder: NanoGrapheneTB,
    n_kpath: int = 201,
    path_text: str = "G X G",
):
    dim_k = len(tb_builder.periodic_dirs)
    if dim_k == 0:
        return None, None, None, None
    if dim_k == 1:
        labels_plain, k_nodes = parse_k_path_1d(path_text)
        k_vec, k_dist, k_node = interpolate_kpath(k_nodes, n_kpath)
        labels = [r"$\Gamma$" if label == "G" else r"$X$" for label in labels_plain]
        return np.array(k_vec), np.array(k_dist), np.array(k_node), labels
    if dim_k == 2:
        raise ValueError("The k-path widget is currently implemented only for 1D periodic systems.")
    raise ValueError("Only 0D, 1D, and 2D cases are supported.")


def project_positions_to_2d(pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    spreads = np.ptp(pos, axis=0)
    axes = np.sort(np.argsort(spreads)[-2:])
    return pos[:, axes], axes


def summarize_geometry(atoms: Atoms) -> str:
    periodic_dirs = [i for i, flag in enumerate(atoms.pbc) if flag]
    n_carbon = sum(1 for symbol in atoms.get_chemical_symbols() if symbol == "C")
    return (
        f"Loaded {len(atoms)} atoms; {n_carbon} carbon atoms kept in the model. "
        f"PBC = {list(map(bool, atoms.pbc))}; periodic directions = {periodic_dirs}."
    )
