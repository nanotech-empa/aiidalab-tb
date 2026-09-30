from pathlib import Path
import json
import time
import numpy as np
from ase.io import read
from threadpoolctl import threadpool_limits
from aiidalab_tb.model import NanoGrapheneTB, solve_hubbard_mean_field_periodic
from aiidalab_tb.widgets import spin_resolved_bands

atoms = read('/home/jovyan/structure-pk-2124.xyz')
atoms.pbc = (True, False, False)
tb = NanoGrapheneTB(atoms, periodic_dirs=[0], shell_tol=0.12, distance_tol=0.1)
tb.set_hoppings([-2.7, 0, -0.27])
start = time.monotonic()
with threadpool_limits(limits=1):
    mf = solve_hubbard_mean_field_periodic(tb, U=3.24, nk1=37, tol=1e-6, max_iter=1000)
    model = tb.build_model(spinful=True, n_up=mf.n_up, n_dn=mf.n_dn, U=3.24)
    channels = spin_resolved_bands(model, np.linspace(-0.5, 0.5, 121)[:, None])
report = dict(hoppings_eV=tb.t_shell, U_eV=3.24, shell_tolerance_A=0.12,
              distance_tolerance_A=0.1, nk=37, threshold=mf.tolerance,
              max_steps=1000, converged=bool(mf.converged), iterations=int(mf.n_iter),
              density_change=float(mf.density_change), elapsed_seconds=time.monotonic()-start)
report['window_bands'] = {}
for spin, energies in zip(["up", "down"], channels):
    selected = ((energies-1.62 >= -0.5) & (energies-1.62 <= 0.5))
    counts = selected.sum(axis=-1)
    report['window_bands'][spin] = dict(min_count=int(counts.min()), max_count=int(counts.max()),
                                      indices=np.flatnonzero(selected.all(axis=0)).tolist())
p=Path(__file__).with_suffix('.json')
p.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
