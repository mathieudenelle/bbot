"""
saut_reference.py — cherche le geste de référence du saut (saut_ref.csv) par CMA-ES, au couple réaliste, AVEC la politique de
départ dans la boucle. À relancer si le robot simulé, BASE ou T_SAUT changent (4 min, 2 coeurs ; uv pip install cma).
  python saut_reference.py
5 courbes (tangage, genou, cheville des 2 jambes ; cou ; roulis symétrique) à 9 noeuds, nulles au début et à la fin de la
fenêtre. Sur le robot nominal seulement : l'ajout de robots randomisés n'a rien amélioré de net (la robustesse vient ensuite, du RL).
"""
import multiprocessing as mp
import pickle
import time

import cma
import numpy as np
import torch
from stable_baselines3 import PPO
import saut_env as V
from train_getup_v4 import vecnorm_de
BASE='runs/saut_v2/ppo_27500016_steps.zip'
NK=9
CSV="saut_ref.csv"
def charger():
    m=PPO.load(BASE,device="cpu",custom_objects=dict(learning_rate=0.,lr_schedule=lambda _:0.))
    vn=pickle.load(open(vecnorm_de(BASE),"rb"))
    s={k:v.numpy().astype(np.float64) for k,v in m.policy.state_dict().items()}
    W=[(s[f"mlp_extractor.policy_net.{i}.weight"],s[f"mlp_extractor.policy_net.{i}.bias"]) for i in(0,2)]+[(s["action_net.weight"],s["action_net.bias"])]
    mu=vn.obs_rms.mean[:44]; sd=np.sqrt(vn.obs_rms.var[:44]+vn.epsilon)
    elu=lambda x:np.where(x>0,x,np.expm1(np.minimum(x,0)))
    def pi(o):
        x=np.clip((o[:44]-mu)/sd,-10,10); x=elu(W[0][0]@x+W[0][1]); x=elu(W[1][0]@x+W[1][1]); return W[2][0]@x+W[2][1]
    return pi
G=None
def table(x,e):
    P=np.vstack([np.zeros(5),x.reshape(NK,5),np.zeros(5)]); tk=np.linspace(0,V.T_SAUT,NK+2)
    D=np.array([np.interp(np.arange(V.T_SAUT)+.5,tk,P[:,j]) for j in range(5)]).T
    n=e.noms.index; R=np.zeros((V.T_SAUT,12)); k=2/(e.hi-e.lo)
    for j,(nom,s,am) in enumerate((("hanche_tangage",1,1),("genou",1,1),("cheville",1,1),("hanche_roulis",-1,.25))):
        g,d=n(nom+"_G"),n(nom+"_D"); R[:,g]=am*D[:,j]*k[g]; R[:,d]=s*am*D[:,j]*k[d]
    c=n("cou_tangage"); R[:,c]=D[:,4]*k[c]
    return R
def jouer(x,dr=False,seed=0,force=1.0,R=None):
    global G
    torch.set_num_threads(1)
    if G is None: G=(charger(),{})
    pi,E=G
    if (dr,force) not in E: E[dr,force]=V.SautEnv(dr=dr,auto=False,cfg=dict(force=force))
    e=E[dr,force]
    o,_=e.reset(seed=seed,options={"depart":"debout"}); e.fort_ok=False
    if R is None: R=table(x,e)
    V.REF[:]=R
    for t in range(30): o,*_=e.step(pi(o))
    e.declencher(); vmin=1; levee=0
    for t in range(V.T_SAUT):
        o,*_=e.step(pi(o)); vmin=min(vmin,e.d.xmat[e.torse][8])
    s=e.sauts[-1]
    if vmin<.6: return s,0.,vmin
    dd=0
    for t in range(45):
        o,_,_,_,i=e.step(pi(o)); dd+=(t>=25)*(i["termes"]["debout"]>0)
    return s,dd/20,min(vmin,e.d.xmat[e.torse][8])
def score(a):
    x,cas=a; f=0
    for dr,seed in cas:
        (g,v,ap,fr,dist,lac,val),deb,vm=jouer(x,dr,seed)
        f+=-(2*min(g,40)+.3*min(v,180))*(.3+.7*deb)*(1 if val else .3)+.15*max(0,dist-10)+.4*max(0,lac-5)+30*max(0,.9-vm)+.02*max(0,fr-80)
    return f/len(cas)+.3*float(x@x)/len(x)
if __name__=="__main__":
    t0=time.time()
    print("depart",jouer(np.zeros(NK*5)),flush=True)
    with mp.Pool(2) as pool:
        es=cma.CMAEvolutionStrategy(np.zeros(NK*5),.12,dict(popsize=22,seed=1,verbose=-9)); k=0
        while time.time()-t0<230:
            k+=1; cas=((False,0),)
            X=es.ask(); es.tell(X,pool.map(score,[(q,cas) for q in X],1))
            if k%40==0:
                b=es.result.xfavorite; np.savetxt(CSV, table(b, V.SautEnv(dr=False)), delimiter=",", fmt="%.5f"); L=[jouer(b,s>0,100+s) for s in range(0,25)]
                print(int(time.time()-t0),"nominal",np.round(L[0][0],1),L[0][1],"| DR neufs garde",np.round(np.mean([l[0][0] for l in L[1:]]),1),"debout",np.mean([l[1]>.8 for l in L[1:]]),flush=True)
