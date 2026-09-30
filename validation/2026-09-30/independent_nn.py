from pathlib import Path
import json,time
import numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).parent/'nearest-neighbor'; out.mkdir(exist_ok=True)
atoms=read('/home/jovyan/structure-pk-2124.xyz'); atoms.pbc=[True,False,False]
a=atoms[[s=='C' for s in atoms.get_chemical_symbols()]]
i,j,R,d=neighbor_list('ijSd',a,3.15)
red=a.get_scaled_positions(wrap=False)
phaseR=R[:,0]+red[j,0]-red[i,0]
# Independent full directed neighbor enumeration: no app bond lists or PythTB.
def h0(k,complete):
 t=np.zeros(len(d)); t[(d>1.2)&(d<1.7)]=-2.7
 # Nearest-neighbor model only.
 h=np.zeros((len(k),len(a),len(a)),complex)
 for b in range(len(d)):
  h[:,i[b],j[b]]+=t[b]*np.exp(2j*np.pi*k*phaseR[b])
 return h
N=len(a); U=3.24; k=np.linspace(-.5,.5,37,endpoint=False)
def solve(complete,seed=123,limit=200,afm=None):
 base=h0(k,complete); m=.05*np.random.default_rng(seed).standard_normal(N) if afm is None else .05*afm
 up=.5+m; dn=.5-m
 for it in range(1,limit+1):
  nxt=[]; ee=[]
  for opp in [dn,up]:
   h=base.copy(); h[:,np.arange(N),np.arange(N)]+=U*opp
   e,v=np.linalg.eigh(h); occ=np.zeros(e.size); occ[np.argsort(e.ravel())[:37*N//2]]=1; occ=occ.reshape(e.shape)
   nxt.append(np.einsum('kib,kb->i',abs(v)**2,occ)/37); ee.append(e)
  newup=.3*nxt[0]+.7*up; newdn=.3*nxt[1]+.7*dn
  err=max(abs(newup-up).max(),abs(newdn-dn).max()); up,dn=newup,newdn
  if err<1e-8: break
 energy=sum(np.sort(e.ravel())[:37*N//2].sum()/37 for e in ee)-U*np.dot(up,dn)
 kp=np.linspace(-.5,.5,201); base=h0(kp,complete); bands=[]
 for opp in [dn,up]:
  h=base.copy(); h[:,np.arange(N),np.arange(N)]+=U*opp; bands.append(np.linalg.eigvalsh(h)-U/2)
 return up,dn,np.array(bands),{'iterations':it,'residual':float(err),'converged':bool(err<1e-8),'total_energy':float(energy),'charge_error':float(abs(up+dn-1).max()),'spin_min':float((up-dn).min()),'spin_max':float((up-dn).max())}
start=time.monotonic()
with threadpool_limits(limits=1):
 for complete in [False]:
  name='full-third-shell' if complete else 'current-shells'
  up,dn,bands,summary=solve(complete)
  np.savez(out/(name+'.npz'),n_up=up,n_dn=dn,bands=bands)
  (out/(name+'.json')).write_text(json.dumps(summary,indent=2)); print(name,summary,'seconds',time.monotonic()-start,flush=True)

# Repeat to actual convergence and compare an explicitly staggered seed.
adj={q:[] for q in range(N)}
for x,y,z in zip(i,j,d):
 if 1.2<z<1.7: adj[x].append(y)
colors=np.zeros(N,int)
for root in range(N):
 if colors[root]: continue
 colors[root]=1; stack=[root]
 while stack:
  x=stack.pop()
  for y in adj[x]:
   if not colors[y]: colors[y]=-colors[x]; stack.append(y)
with threadpool_limits(limits=1):
 for name,afm in [('random-converged',None),('staggered-converged',colors)]:
  up,dn,bands,summary=solve(False,limit=1500,afm=afm)
  np.savez(out/(name+'.npz'),n_up=up,n_dn=dn,bands=bands)
  (out/(name+'.json')).write_text(json.dumps(summary,indent=2)); print(name,summary,'seconds',time.monotonic()-start,flush=True)
