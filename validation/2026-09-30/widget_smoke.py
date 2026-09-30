from pathlib import Path
import json
import numpy as np
from ase.io import read
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
from aiida import load_profile
load_profile()
from aiidalab_tb import widgets
out=Path(__file__).parent/'nearest-neighbor'
app=widgets.TightBindingApp()
app.structure_selector.structure=read('/home/jovyan/structure-pk-2124.xyz')
for axis,checkbox in enumerate(app.pbc_checkboxes): checkbox.value=(axis==0)
app.t_text.value='-2.7'; app.u_text.value='3.24'; app.dist_tol.value=.1; app.k_path.value='X G X'
assert app.scf_tol.value==1e-5
assert app.energy_reference.value=='neutral'
figures=[]
def save_plot():
 fig=widgets.plt.gcf(); ax=fig.axes[0]
 figures.append((ax.get_ylabel(),np.array([line.get_ydata() for line in ax.lines[:208]])))
 fig.savefig(out/'updated-app-bands.png',dpi=180)
 widgets.plt.close(fig)
widgets.plt.show=save_plot
with threadpool_limits(limits=1): app._on_plot_bands(None)
assert len(figures)==1
mf=app._state['mf']; assert mf is not None
assert mf.converged and mf.density_change<1e-5
assert len(app._state['tb'].bonds_by_shell[1])==140
assert figures[0][0]=='E − U/2 (eV)'
assert abs(figures[0][1].mean())<1e-12
report={'converged':mf.converged,'iterations':mf.n_iter,'threshold':mf.tolerance,'achieved_delta_n':mf.density_change,'n_kpts':app.n_kpts.value,'first_neighbor_bonds':140,'display_label':figures[0][0]}
(out/'updated-app-validation.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
np.savez(out/'updated-app-result.npz',n_up=mf.n_up,n_dn=mf.n_dn,plotted_bands=figures[0][1])
for w in list(widgets.ipw.widgets.widget._instances.values()):
 try: w.close()
 except Exception: pass
