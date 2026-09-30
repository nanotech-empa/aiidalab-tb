from pathlib import Path
import json,hashlib
import numpy as np
from ase.io import read
from threadpoolctl import threadpool_limits
from aiidalab_tb.model import NanoGrapheneTB
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).parent/'nearest-neighbor'
raw=np.load(out/'reproduction.npz'); independent=np.load(out/'current-shells.npz'); converged=np.load(out/'random-converged.npz'); staggered=np.load(out/'staggered-converged.npz')
indbands=np.sort(independent['bands'].transpose(1,0,2).reshape(201,-1),axis=1)
cbands=np.sort(converged['bands'].transpose(1,0,2).reshape(201,-1),axis=1)
sbands=np.sort(staggered['bands'].transpose(1,0,2).reshape(201,-1),axis=1)
summary={'geometry_sha256':hashlib.sha256(Path('/home/jovyan/structure-pk-2124.xyz').read_bytes()).hexdigest(),'t1_eV':-2.7,'U_eV':3.24,'bond_tolerance_angstrom':.1,'n_k_SCf':37,'offset_eV':1.62,'app_vs_independent_eigenvalue_max_error_eV':float(abs(raw['bands']-1.62-indbands).max()),'app_vs_independent_density_max_error':float(max(abs(raw['n_up']-independent['n_up']).max(),abs(raw['n_dn']-independent['n_dn']).max())),'200_to_converged_max_band_change_eV':float(abs(cbands-indbands).max()),'random_to_staggered_max_band_change_eV':float(abs(cbands-sbands).max()),'random_to_staggered_density_error_up':float(abs(converged['n_up']-staggered['n_up']).max()),'random_to_staggered_density_error_swapped':float(abs(converged['n_up']-staggered['n_dn']).max()),'converged_band_gap_eV':float(cbands[:,104:].min()-cbands[:,:104].max())}
print(json.dumps(summary,indent=2)); (out/'validation.json').write_text(json.dumps(summary,indent=2))
fig,axes=plt.subplots(1,2,figsize=(7.6,8),sharey=True)
x=raw['k'][:,0]*2*np.pi/17.312057771247
for ax,bands,title,col in zip(axes,[raw['bands'],cbands],['Current app: raw energy','Converged: E − U/2'],['black','red']):
 ax.plot(x,bands,c=col,lw=.8)
 ax.set(ylim=(-2.5,2.5),xlim=(x[0],x[-1]),xticks=[x[0],0,x[-1]],xticklabels=['X','Γ','X'],title=title,ylabel='Energy (eV)')
 ax.axhline(0,c='.8',lw=.5)
fig.suptitle('C104H32 · t₁ = −2.7 eV · U = 3.24 eV · bond tolerance = 0.1 Å',fontsize=11)
fig.tight_layout(); fig.savefig(out/'nearest-neighbor-comparison.png',dpi=160)
