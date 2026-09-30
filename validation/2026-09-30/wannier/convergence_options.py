import time,json
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from threadpoolctl import threadpool_limits
import numpy as np
from scipy.linalg import qr
from ase.io import read
from pythtb import Mesh,WFArray,Wannier
from aiidalab_tb.model import NanoGrapheneTB
start=time.monotonic()
a=read('/home/jovyan/structure-pk-2124.xyz');a.pbc=[True,False,False]
t=NanoGrapheneTB(a,distance_tol=.1);t.set_hoppings([-2.7]);d=np.load('/home/jovyan/tb-band-audit/nearest-neighbor/updated-app-result.npz')
m=t.build_model();m.set_onsite(3.24*(d['n_dn']-.5),mode='reset')
with threadpool_limits(limits=1):
 for nk,alpha in [(31,.5),(61,1.0)]:
  mesh=Mesh(['k']);mesh.build_grid((nk,));s=WFArray(m.lattice,mesh);s.solve_model(m)
  _,_,p=qr(s.states()[0,50:54,:],pivoting=True)
  w=Wannier(s);w.project([[(int(i),1.)] for i in p[:4]],band_idxs=list(range(50,54)))
  log=StringIO();start=time.monotonic()
  with redirect_stdout(log): w.maxloc(alpha=alpha,max_iter=30000,tol=1e-8,grad_min=1e-3,verbose=True)
  print('nk',nk,'alpha',alpha,'seconds',time.monotonic()-start,'spread',sum(w.spread),flush=True)
  print('\n'.join(log.getvalue().splitlines()[-4:]),flush=True)
  Path(f'/home/jovyan/tb-band-audit/wannier/convergence-{nk}-{alpha}.log').write_text(log.getvalue())
