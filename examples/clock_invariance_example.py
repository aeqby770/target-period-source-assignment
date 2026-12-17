"""Two analytic examples for the installed ReSPI API; no benchmark data.
The group labels partition observations and are never features. The printed
truth is used only after the held-out predictions have been computed.
"""
from pathlib import Path
import os
CONFIG = {"paths": {"output": Path("respi_demo")}, "threads": os.cpu_count(), "plot": {}}
os.environ["OMP_NUM_THREADS"]=str(CONFIG["threads"])
import pandas as pd
import numpy as np
import respi

def observe(time,group,y,mask):
    return dict(signal=np.where(mask,y,0.),mask=mask,time=time,period=np.arange(12.,48.01,.5),
        time_unit='h',trace_id=np.arange(len(group)).astype(str),run_index=group,
        run_names=np.unique(group).astype(str),tau_selected=np.zeros(len(y)))

def infer(obs,fg,bg,front,back):
    group=obs['run_index'];known=group<8
    ref=dict(training=known,qualified=known,reference=np.where(known,front,np.nan),
        background_qualified=known,background_reference=np.where(known,back,np.nan),
        foreground_waveform=np.where(known[:,None],fg,np.nan),
        background_waveform=np.where(known[:,None],bg,np.nan),
        source_id=obs['trace_id'],unit=group.astype(str))
    model,info=respi.fit(obs,ref)
    result=respi.predict(model,obs)
    print('Estimated pair leverage:',info['pair_leverage'])
    return model,result

t=np.arange(145.)
g=np.repeat(np.arange(14),12);cell=np.tile(np.arange(12),14)
front=19.5+.5*((g+1)%4)+.5*(cell%4)
front[g>=8]=20.5+.5*(cell[g>=8]%4)+2.*(g[g>=8]>=12)
back=27.5+1.*(cell%4)
phase_f=2*np.pi*t/front[:,None]+np.sqrt(2)*cell[:,None]
phase_b=2*np.pi*t/back[:,None]+.19*cell[:,None]
F=np.cos(phase_f)+.18*np.sin(2*phase_f)
B=np.cos(phase_b)+.18*np.cos(2*phase_b)
gain=2.**((g%4)*2-3.)
y=F+gain[:,None]*B
obs=observe(t,g,y,np.ones_like(y,bool))
params,pred=infer(obs,F,B,front,back)
# Reuse the fitted first example through the public CSV API. Only the six
# new runs go into this table; no truth columns or resolved signals are used.
dest=CONFIG["paths"]["output"]
dest.mkdir(exist_ok=False)
respi.save(params,dest/"calibration.npz")
held=g>=8
traces=pd.DataFrame(dict(trace_id=np.repeat(np.char.add("cell_",np.char.zfill(obs["trace_id"][held],3)),len(t)),
                          run=np.repeat(np.char.add("run_",np.char.zfill(g[held].astype(str),2)),len(t)),
                          condition=np.repeat(np.where(g[held]>=12,"shift","control"),len(t)),
                          x=np.tile(t,held.sum()),signal_y=y[held].ravel()))
traces.to_csv(dest/"mixed.csv",index=False,encoding="utf8",lineterminator="\n")
query=respi.predict(respi.load(dest/"calibration.npz",case=0),pd.read_csv(dest/"mixed.csv"),input_time_unit="h")
report=respi.write_predictions(query,dest/"periods.csv")
matched=report.set_index("trace_id").reindex(traces.trace_id.unique())
np.testing.assert_allclose(matched.period.to_numpy(),pred["estimate"][0,held],atol=1e-7,rtol=1e-7)
print("Held-out predictions:",len(report),"traces in",report.run.nunique(),"runs ->",dest)
v=pred['group_mean'][0,8:]
print('Harmonic companion, positive gain changes')
print('Gain | true target period | inferred target period | inferred target envelope')
print(np.column_stack((gain.reshape(-1,12)[8:,0],front.reshape(-1,12)[8:].mean(1),v,
     pred['foreground_amplitude_envelope_rms'][0,g>=8].reshape(6,-1).mean(1))))
print('Gain-only range:',np.ptp(v[:4]),'Matched shifts:',v[4:]-v[:2])

t=np.arange(164.)
g=np.repeat(np.arange(12),10);cell=np.tile(np.arange(10),12)
front=20.+(g%3)+.5*cell
front[g>=8]=21.+.5*cell[g>=8]+2.*(g[g>=8]>=10)
back=np.full(len(g),31.)
F=np.cos(2.*np.pi*t/front[:,None]+cell[:,None])
B=np.broadcast_to(np.exp(-t/204.)*np.cos(.2*t+.0001*t*t)+.2*np.cos(.47*t),F.shape)
gain=np.where(g<8,2.**(g//2-2),2.**(2*(g-9)))
y=F+gain[:,None]*B
obs=observe(t,g,y,np.broadcast_to(np.arange(len(t))%7!=0,F.shape))
params,pred=infer(obs,F,B,front,back)
v=pred['group_mean'][0,8:]
print('A common nonstationary background with missing observations')
print('Group means:',v)
print('Gain-only differences:',v[1::2]-v[::2],'True period shifts: 2.0, recovered:',v[2:]-v[:2])
