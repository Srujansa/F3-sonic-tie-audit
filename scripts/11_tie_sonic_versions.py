import lasio, segyio, numpy as np, pandas as pd, warnings
from scipy.ndimage import uniform_filter1d, median_filter
from sklearn.ensemble import GradientBoostingRegressor
warnings.filterwarnings("ignore")
import os
from pathlib import Path
# put the 4 LAS files, 4 _5x5.sgy files and 4 time-depth files (f201, f03-2, f03-4, f06-1) in F3_Project/tie_data/
U=os.environ.get("TIE_DATA",str(Path(__file__).resolve().parent.parent/"tie_data"))+os.sep
W={"F02-1":"f201","F03-2":"f03-2","F03-4":"f03-4","F06-1":"f06-1"}
LO,HI=600,1400

logs={}
for w in W:
    df=lasio.read(U+f"{w}_logs.las").df()
    d=df[["DT","GR"]].dropna().copy(); d["depth"]=d.index; d["well"]=w
    logs[w]=d
data=pd.concat(logs.values(),ignore_index=True)

def load_td(fn):
    td=pd.read_csv(U+fn,sep="\t"); td.columns=["MD","TVD","TVDSS","TWT","Vint"]
    td=td[td.TWT.cummax()==td.TWT]; td=td[td.TWT.diff().fillna(1)>0]
    return td.reset_index(drop=True)

def ricker(f0,dt=0.001,L=0.14):
    t=np.arange(-L/2,L/2+dt,dt); a=(np.pi*f0*t)**2
    return (1-2*a)*np.exp(-a)

def synth(depth,dt_usft,t0,tgrid,f0=40):
    v=304800/dt_usft                                   # m/s
    t=t0+2000*np.concatenate([[0],np.cumsum(np.diff(depth)/v[:-1])])   # ms
    vt=np.interp(tgrid,t,v)
    vt=uniform_filter1d(vt,5)
    r=np.zeros_like(vt); r[1:]=np.diff(vt)/(vt[1:]+vt[:-1])
    return np.convolve(r,ricker(f0),mode="same"), t[-1]-t0

def corr(a,b): return float(np.corrcoef(a,b)[0,1])

# ---- 0. is the TD table consistent with the LAS sonic? ----
print("TD table vs LAS sonic (window 600-1400 m): one-way TWT difference at base")
for w,fn in W.items():
    td=load_td(fn); te=logs[w][(logs[w].depth>=LO)&(logs[w].depth<=HI)]
    t0=np.interp(LO,td.MD,td.TWT)
    _,T=synth(te.depth.values,te.DT.values,t0,np.arange(t0,t0+800,1.0))
    ttd=np.interp(HI,td.MD,td.TWT)-t0
    print(f"  {w}: sonic-integrated {T:.1f} ms vs TD table {ttd:.1f} ms  (diff {T-ttd:+.1f} ms)")

# ---- 1. tie experiment ----
POL=-1    # seismic polarity opposite to synthetic in 2 of 4 wells earlier; applied to all wells
rows=[]
for w,fn in W.items():
    td=load_td(fn); tr=data[data.well!=w]
    te=logs[w][(logs[w].depth>=LO)&(logs[w].depth<=HI)].reset_index(drop=True)
    d=te.depth.values
    dt_true=median_filter(te.DT.values,size=11)
    m=GradientBoostingRegressor(loss="quantile",alpha=0.5,n_estimators=200,max_depth=3,learning_rate=0.05,random_state=0)
    m.fit(tr[["GR","depth"]],tr.DT)
    variants={
        "true sonic (LAS)":dt_true,
        "ML P50 (GR+depth)":m.predict(te[["GR","depth"]]),
        "depth trend":np.polyval(np.polyfit(tr.depth,tr.DT,3),d),
        "constant DT":np.full_like(dt_true,tr[(tr.depth>=LO)&(tr.depth<=HI)].DT.mean()),
    }
    with segyio.open(U+f"{w}_5x5.sgy",ignore_geometry=True) as s:
        seis=s.trace.raw[12].astype(float); st=s.samples
    t0=np.interp(LO,td.MD,td.TWT)
    tgrid=np.arange(t0,t0+800,1.0)
    sT=np.interp(tgrid,st,seis)
    _,Ttrue=synth(d,dt_true,t0,tgrid)
    sl=slice(40,int(Ttrue)-40)
    syn_true,_=synth(d,dt_true,t0,tgrid)
    for name,dtv in variants.items():
        syn,T=synth(d,dtv,t0,tgrid)
        # tie quality vs seismic: allow a bulk shift of +-10 ms (a normal tie step)
        best=max(((L,POL*corr(np.roll(syn,L)[sl],sT[sl])) for L in range(-10,11)),key=lambda x:abs(x[1]))
        rows.append({"well":w,"sonic":name,"tie_corr@0":round(POL*corr(syn[sl],sT[sl]),3),
                     "tie_corr_best(+-10ms)":round(best[1],3),"shift_ms":best[0],
                     "syn_vs_true_syn":round(corr(syn[sl],syn_true[sl]),3),
                     "TWT_drift_ms":round(T-Ttrue,1)})
res=pd.DataFrame(rows)
print("\n",res.to_string(index=False))
print("\nmean over 4 wells")
print(res.groupby("sonic")[["tie_corr@0","tie_corr_best(+-10ms)","syn_vs_true_syn"]].mean().round(3))

print("\n--- why? how much of the sonic's depth structure does ML capture? ---")
for w in W:
    tr=data[data.well!=w]; te=logs[w][(logs[w].depth>=LO)&(logs[w].depth<=HI)]
    m=GradientBoostingRegressor(loss="quantile",alpha=0.5,n_estimators=200,max_depth=3,learning_rate=0.05,random_state=0).fit(tr[["GR","depth"]],tr.DT)
    p=m.predict(te[["GR","depth"]]); y=te.DT.values
    k=np.ones(333)/333   # ~50 m smoothing
    ys=np.convolve(y,k,"same")[200:-200]; ps=np.convolve(p,k,"same")[200:-200]
    print(f"  {w}: std true DT {y.std():5.1f} | std ML DT {p.std():5.1f} | corr(ML,true) raw {np.corrcoef(p,y)[0,1]:.2f} | 50m-smoothed {np.corrcoef(ps,ys)[0,1]:.2f} | reflectivity RMS true {np.sqrt(np.mean(np.diff(304800/y)**2)):.2f} vs ML {np.sqrt(np.mean(np.diff(304800/p)**2)):.2f} (m/s per sample)")

print("\n--- scale check: correlation of ML vs true DT after removing the 50 m trend (reflector-scale part) ---")
for w in W:
    tr=data[data.well!=w]; te=logs[w][(logs[w].depth>=LO)&(logs[w].depth<=HI)]
    m=GradientBoostingRegressor(loss="quantile",alpha=0.5,n_estimators=200,max_depth=3,learning_rate=0.05,random_state=0).fit(tr[["GR","depth"]],tr.DT)
    p=m.predict(te[["GR","depth"]]); y=median_filter(te.DT.values,size=11)
    k=np.ones(333)/333
    hp_y=(y-np.convolve(y,k,"same"))[200:-200]; hp_p=(p-np.convolve(p,k,"same"))[200:-200]
    print(f"  {w}: corr(high-pass ML, high-pass true) = {np.corrcoef(hp_p,hp_y)[0,1]:.2f} | high-pass std true {hp_y.std():.1f} vs ML {hp_p.std():.1f}")
