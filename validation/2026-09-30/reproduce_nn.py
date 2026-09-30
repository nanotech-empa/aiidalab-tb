from pathlib import Path
import json, time
import numpy as np
from threadpoolctl import threadpool_limits
from ase.io import read
from aiidalab_tb.model import NanoGrapheneTB, solve_hubbard_mean_field_periodic, build_reduced_path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).parent/'nearest-neighbor'; out.mkdir(exist_ok=True)
atoms=read('/home/jovyan/structure-pk-2124.xyz'); atoms.pbc=[True,False,False]
tb=NanoGrapheneTB(atoms,shell_tol=.12,distance_tol=.1); tb.set_hoppings([-2.7])
start=time.monotonic()
with threadpool_limits(limits=1):
 mf=solve_hubbard_mean_field_periodic(tb,U=3.24,nk1=37)
 model=tb.build_model(spinful=True,n_up=mf.n_up,n_dn=mf.n_dn,U=3.24)
 k=np.linspace(-.5,.5,201).reshape(-1,1)
 bands=np.asarray(model.solve_ham(k_pts=k))
np.savez(out/'reproduction.npz',k=k,bands=bands,n_up=mf.n_up,n_dn=mf.n_dn,mf_evals=mf.evals,converged=mf.converged,n_iter=mf.n_iter)
summary={'seconds':time.monotonic()-start,'converged':mf.converged,'iterations':mf.n_iter,'charge_min':float(mf.charge_density.min()),'charge_max':float(mf.charge_density.max()),'spin_min':float(mf.spin_density.min()),'spin_max':float(mf.spin_density.max()),'total_spin':float(mf.spin_density.sum()),'energy_per_cell':mf.total_energy_proxy,'centered_PH_error':float(np.max(np.abs((bands-1.62)+(bands-1.62)[:,::-1])))}
print(json.dumps(summary,indent=2),flush=True)
(out/'reproduction.json').write_text(json.dumps(summary,indent=2))
fig,axes=plt.subplots(1,2,figsize=(9,8),sharey=True)
for ax,offset,title,col in zip(axes,[0,1.62],['Current app: raw eigenvalues','Same calculation: E − U/2'],['black','red']):
 ax.plot(k[:,0],bands-offset,color=col,lw=.8)
 ax.set(ylim=(-2.5,2.5),xlim=(-.5,.5),xticks=[-.5,0,.5],xticklabels=['X','Γ','X'],title=title,ylabel='Energy (eV)')
 ax.axhline(0,c='.8',lw=.5)
fig.tight_layout(); fig.savefig(out/'energy-zero-comparison.png',dpi=150)
