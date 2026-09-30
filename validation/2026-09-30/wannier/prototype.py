from pathlib import Path
import numpy as np
import json,time
from scipy.linalg import qr
from threadpoolctl import threadpool_limits
from ase.io import read
from pythtb import Mesh, WFArray, Wannier
from aiidalab_tb.model import NanoGrapheneTB
out=Path(__file__).parent
atoms=read('/home/jovyan/structure-pk-2124.xyz');atoms.pbc=[True,False,False]
builder=NanoGrapheneTB(atoms,distance_tol=.1);builder.set_hoppings([-2.7])
dens=np.load('/home/jovyan/tb-band-audit/nearest-neighbor/updated-app-result.npz')
model=builder.build_model();model.set_onsite(3.24*(dens['n_dn']-.5),mode='reset')
mesh=Mesh(['k']);mesh.build_grid((61,))
with threadpool_limits(limits=1):
 states=WFArray(model.lattice,mesh);states.solve_model(model)
 bands=list(range(50,54)); e=states.energies
 print('Selected band energy ranges:',[(float(e[:,i].min()),float(e[:,i].max())) for i in bands],flush=True)
 print('Gap to other bands:',float(np.min(e[:,50]-e[:,49])),float(np.min(e[:,54]-e[:,53])),flush=True)
 # Pivoted QR chooses four atomic trial functions spanning the Gamma subspace.
 _,_,piv=qr(states.states()[0,bands,:],pivoting=True)
 trial_sites=piv[:4];print('Trial carbon indices:',trial_sites.tolist(),flush=True)
 wf=Wannier(states);wf.project([[(int(i),1.)] for i in trial_sites],band_idxs=bands)
 before=float(sum(wf.spread));print('Initial spreads:',wf.spread,flush=True)
 wf.maxloc(max_iter=1000,tol=1e-8,grad_min=1e-5,verbose=False)
 print('Final spreads:',wf.spread,flush=True)
 u=wf.tilde_states.states(flatten_spin_axis=True)
 k=mesh.get_k_points().reshape(-1,1)
 h=model.hamiltonian(k_pts=k)
 hw=u.conj()@h@u.swapaxes(-1,-2)
 hr=np.fft.fft(hw,axis=0)/len(k);r=np.rint(np.fft.fftfreq(len(k))*len(k)).astype(int)
 test_k=np.linspace(-.5,.5,402).reshape(-1,1)
 hnew=np.einsum('kr,rij->kij',np.exp(2j*np.pi*test_k*r[None,:]),hr)
 predicted=np.linalg.eigvalsh(hnew);reference=model.solve_ham(k_pts=test_k)[:,bands]
 summary={'n_wannier':4,'spin':'up','nk':61,'trial_carbon_indices':trial_sites.tolist(),'initial_total_spread':before,'final_total_spread':float(sum(wf.spread)),'orthonormality_error':float(abs(u.conj()@u.swapaxes(-1,-2)-np.eye(4)).max()),'mesh_spectrum_error_eV':float(abs(np.linalg.eigvalsh(hw)-e[:,bands]).max()),'independent_k_spectrum_error_eV':float(abs(predicted-reference).max()),'hermiticity_error_eV':float(abs(hnew-hnew.conj().swapaxes(-1,-2)).max())}
 print(json.dumps(summary,indent=2),flush=True)
 (out/'prototype.json').write_text(json.dumps(summary,indent=2));np.savez(out/'prototype.npz',R=r,H_R=hr,wannier=wf.wannier,centers=wf.get_centers(cartesian=True),spreads=wf.spread,k=test_k,predicted=predicted,reference=reference)
