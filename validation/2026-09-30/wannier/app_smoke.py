from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from ase.io import read
from aiida import load_profile
load_profile()
import matplotlib
matplotlib.use('Agg')
from aiidalab_tb import widgets
out=Path(__file__).parent
app=widgets.TightBindingApp()
app.structure_selector.structure=read('/home/jovyan/structure-pk-2124.xyz')
for i,w in enumerate(app.pbc_checkboxes):w.value=i==0
app.t_text.value='-2.7';app.u_text.value='3.24';app.k_path.value='X G X'
app.energy_min.value=-.6;app.energy_max.value=.6
counter=[0]
def save():
 counter[0]+=1
 fig=widgets.plt.gcf(); fig.savefig(out/f'app-figure-{counter[0]:02d}.png',dpi=130)
 widgets.plt.close(fig)
widgets.plt.show=save
with threadpool_limits(limits=1):
 app._on_plot_bands(None)
 assert app._state['mf'].converged
 old_model=app._state['model']; old_mf=app._state['mf']
 def no_scf(*args,**kwargs):raise AssertionError('Wannier postprocessing attempted SCF')
 app._ensure_solution=no_scf
 p=app.wannier_panel
 assert p.available and p.energy_min.value==-.5 and p.energy_max.value==.5 and p.n_wannier.value==4
 p._on_run(None)
 assert set(p.results)=={'up','down'},p.status.value
 report={spin:r.metrics for spin,r in p.results.items()}
 print(json.dumps(report,indent=2),flush=True)
 p.overlay.value=True
 p.hop_cutoff.value=.03
 assert app._state['model'] is old_model and app._state['mf'] is old_mf
 p.both_spins.value=True
 for spin in ['up','down']:
  r=p.results[spin]; simple=p.simplified[spin][2]
  report[spin]['cutoff_eV']=.03
  report[spin]['simplification_error_eV']=float(np.max(abs(simple-r.reduced_bands)))
  report[spin]['centers_A']=r.centers.tolist()
  assert r.metrics['independent_k_band_error_eV']<1e-6
 from aiidalab_tb.wannier_widgets import export_results
 (out/'wannier-model.zip').write_bytes(export_results(p.results,p.source,.03))
 (out/'app-validation.json').write_text(json.dumps(report,indent=2))
 print('POSTPROCESSING AND CUTOFF PASSED; parent SCF untouched',flush=True)
 print(json.dumps({s:report[s]['simplification_error_eV'] for s in report}),flush=True)
for w in list(widgets.ipw.widgets.widget._instances.values()):
 try:w.close()
 except Exception:pass
