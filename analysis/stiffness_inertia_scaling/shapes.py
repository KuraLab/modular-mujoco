"""Compare full phase curves on a common dimensionless grid and dissect equal-ratio sweeps."""
import numpy as np
import pandas as pd
from settings import D, tag, C, WEAK
from reduce_grid import write, PARTS

BASE=tag(1,1)
COLS=[f'g{i}' for i in range(16)]


def sample(g,z):
    grid=g.Omega.to_numpy()
    i=np.searchsorted(grid,z)
    if i<len(g) and np.isclose(grid[i],z,rtol=1e-10):
        a=b=i
    elif i>0 and np.isclose(grid[i-1],z,rtol=1e-10):
        a=b=i-1
    elif i==0 or i>=len(g):
        return 'outside',None
    else:
        a,b=i-1,i
    for j in (a,b):
        if g.status.iloc[j]!='ok':
            return g.status.iloc[j],None
    p=0 if a==b else (z-grid[a])/(grid[b]-grid[a])
    y=(1-p)*g[COLS].iloc[a].to_numpy()+p*g[COLS].iloc[b].to_numpy()
    if abs(y-y[(-np.arange(16))%16]).max()/2<WEAK:
        return 'weak',None
    return 'ok',y


def compare(g,cond):
    base=cond.set_index('key').loc[BASE]
    scale=np.pi*np.sqrt(base.J/base.k)
    rows=[]
    refs=g[g.key==BASE]
    for key,r in g.groupby('key'):
        param=cond[cond.key==key].iloc[0]
        for x in np.arange(10,33)/10:
            z=scale*x
            state,y=sample(r,z)
            ref_state,y0=sample(refs,z)
            item=dict(key=key,base_x=x,Omega=z,x=z*np.sqrt(param.k/param.J)/np.pi,
                      status=state,ref_status=ref_state)
            if y is not None:
                v=y/abs(y).max()
                item.update(zip(COLS,y))
                item.update(zip(['n'+str(i) for i in range(16)],v))
                item['peak']=abs(y).max()
                if y0 is not None:
                    item['peak_ratio']=abs(y).max()/abs(y0).max()
                    item['raw_rms']=np.sqrt(np.mean((y-y0)**2))
                    item['shape_rms']=np.sqrt(np.mean((v-y0/abs(y0).max())**2))
                    item['cosine']=y@y0/np.linalg.norm(y)/np.linalg.norm(y0)
            rows.append(item)
    write(rows,'shape_comparison')


def budget(h,cond):
    # Exact split of the signed a1 projection, including division by actual k.
    keys=[tag(v,v) for v in C]
    base=pd.read_csv(D/'trials'/(BASE+'.csv')).sort_values(['tick','ip'])
    rows=[]
    for key in keys:
        t=pd.read_csv(D/'trials'/(key+'.csv')).sort_values(['tick','ip'])
        param=cond[cond.key==key].iloc[0]
        for tick in range(50,501,10):
            r=t[(t.tick==tick)&(t.ip<16)]
            r0=base[(base.tick==tick)&(base.ip<16)]
            item=dict(key=key,x=tick/100,lk=param.lk)
            proj=np.sin(np.pi*r.psi_pi.to_numpy())[:,None]*np.array([-1,1])/(8*4*.3927)
            for name in ('fluid','yaw_inertia','drive_inertia'):
                def values(t):
                    amps=t[[name+i+'_amp' for i in '12']].to_numpy()
                    phase=np.deg2rad(t[[name+i+'_deg' for i in '12']].to_numpy())
                    return amps,np.cos(phase)
                a0,c0=values(r0)
                a,c=values(r)
                c=np.where(np.isnan(c),c0,c)
                c0=np.nan_to_num(np.where(np.isnan(c0),c,c0))
                c=np.nan_to_num(c)
                k0=cond[cond.key==BASE].k.item()
                amp=(proj*(a/param.k-a0/k0)*(c+c0)/2).sum()
                phase=(proj*(a/param.k+a0/k0)*(c-c0)/2).sum()
                actual=np.sin(np.pi*r.psi_pi.to_numpy())@(r[name].to_numpy()-r0[name].to_numpy())/8
                np.testing.assert_allclose(amp+phase,actual,atol=1e-10)
                item.update({name+'_amp_k':amp,name+'_phase':phase,name+'_Nm_mean':a.mean()})
            for name in ['yaw','yaw_v','yaw_a','theta1','q1','fluid1','yaw_inertia1']:
                for suffix in ('amp','deg'):
                    field=name+'_'+suffix
                    item['anti_'+field]=r[field].iloc[0]
            rows.append(item)
    table=pd.DataFrame(rows).merge(h,on=['key','x','lk'],validate='one_to_one')
    write(table,'equal_budget')


if __name__=='__main__':
    cond=pd.read_csv(D/'conditions.csv')
    compare(pd.read_csv(D/'gamma.csv'),cond)
    budget(pd.read_csv(D/'harmonics.csv'),cond)
