"""Reduce every phase grid, including failed trials. No selection by fit error."""
import numpy as np
import pandas as pd
from settings import (D, CASES, METRICS, DIRECTION, MIN_DEG, WEAK, STAGES, OLD, tag)
from summarize import interior, roots, PARTS, ORD, fourier


def write(frame,name):
    pd.DataFrame(frame).to_csv(D/(name+'.csv'),index=False,float_format='%.13g')


def quality(r,fd=False):
    if not r.steady or (fd and not r.fd_steady):
        return 'unsettled'
    if min(r.motor_min_deg, r.fd_min_deg if fd else np.inf)<MIN_DEG:
        return 'low_drive'
    return 'weak' if r.strength<WEAK else 'ok'


def reduce_case(t,meta):
    key=meta['key']
    t=t.sort_values(['tick','ip'])
    size=len(t)//20
    np.testing.assert_array_equal(t.ip,np.tile(np.arange(20),size))
    assert t.groupby('tick').size().eq(20).all()
    assert t.key.eq(key).all() and t.residual.abs().max()<1e-10
    def data(col):
        return t[col].to_numpy().reshape(size,20)
    p=data('psi_pi')[0,:16]*np.pi
    g=data('gamma')
    y=g[:,:16]
    a=fourier(p,y.T).T
    even=(y+y[:,(-np.arange(16))%16])/2
    motor=np.rad2deg(np.minimum(data('theta1_amp'),data('theta2_amp')))
    x=data('x')[:,0]
    strength=abs(y-even).max(axis=1)
    frame=pd.DataFrame(dict(key=key,x=x,lk=meta['lk'],lj=meta['lj'],k=meta['k'],J=meta['J'],
        Omega=np.pi*x*np.sqrt(meta['J']/meta['k']),strength=strength,max_gamma=abs(y).max(axis=1),
        even=abs(even).max(axis=1),steady=data('steady')[:,:16].all(axis=1),
        fd_steady=data('steady')[:,16:].all(axis=1),n_failed=(1-data('steady')).sum(axis=1),
        motor_min_deg=motor[:,:16].min(axis=1),fd_min_deg=motor[:,16:].min(axis=1),
        max_dg=data('dg').max(axis=1),max_dv=data('dv').max(axis=1),
        max_drift=abs(data('yaw_drift')).max(axis=1),
        s0=a@ORD,spi=a@(ORD*(-1)**ORD),fd0=(g[:,17]-g[:,16])/(.05*np.pi),
        fdpi=(g[:,19]-g[:,18])/(.05*np.pi)))
    for col in ['speed','rom','torque','motor_rom']:
        frame['max_'+col]=np.maximum(data(col+'1'),data(col+'2')).max(axis=1)
    for i in ORD:
        frame[f'a{i}']=a[:,i-1]
    for name in PARTS:
        v=fourier(p,data(name)[:,:16].T)
        for i in (1,2):
            frame[name+str(i)]=v[i-1]
    for i in ('1','2'):
        frame['closure'+i]=frame['a'+i]-frame[[name+i for name in PARTS]].sum(axis=1)
    frame['pair']=frame.fluid1+frame.yaw_inertia1
    frame['status']=[quality(r) for r in frame.itertuples()]
    frame['fd_status']=[quality(r,True) for r in frame.itertuples()]
    frame['state']=np.select([(frame.s0<0)&(frame.spi<0),frame.s0<0,frame.spi<0],
                             ['both','in','anti'],default='other')
    norm=np.divide(y,frame.max_gamma.to_numpy()[:,None],out=np.full_like(y,np.nan),
                   where=(frame.status.to_numpy()=='ok')[:,None])
    curves=pd.DataFrame({'key':key,'x':x,'Omega':frame.Omega,'status':frame.status})
    for i in range(16):
        curves['g'+str(i)]=y[:,i]
        curves['n'+str(i)]=norm[:,i]
    eq=[]
    for r,coeff in zip(frame.itertuples(),a):
        for psi,s in interior(coeff):
            eq.append(dict(key=key,x=r.x,Omega=r.Omega,status=r.status,psi_pi=psi,slope=s,
                           stability='stable' if s<0 else 'unstable' if s>0 else 'neutral'))
    return frame,curves,eq


def crossings(r):
    x=r.x.to_numpy()
    rows=[]
    for name in METRICS+['pair']:
        y=r[name].to_numpy()
        col='fd_status' if name.startswith('fd') else 'status'
        for i,b in roots(x,y):
            q=r.iloc[i:i+2]
            state=next((s for s in ['unsettled','low_drive','weak'] if q[col].eq(s).any()),'ok')
            sign=int(np.sign(y[i+1]-y[i]))
            item=dict(key=r.key.iloc[0],metric=name,x=b,omega=np.pi*b,Omega=np.interp(b,x,r.Omega),
                direction=sign,target=int(sign==DIRECTION.get(name,1)),left=x[i],right=x[i+1],
                quality=state,motor_min_deg=q.motor_min_deg.min(),speed=q.max_speed.max(),
                rom=q.max_rom.max(),torque=q.max_torque.max())
            for term in ['strength','a1','a2','a3','s0','spi','pair']+[p+n for p in PARTS for n in '12']:
                item[term]=np.interp(b,x,r[term])
            rows.append(item)
    return rows


def bands(r):
    x=r.x.to_numpy()
    for method,u,v,col in [('Fourier','s0','spi','status'),('direct','fd0','fdpi','fd_status')]:
        lvals,rvals=r[u].to_numpy(),r[v].to_numpy()
        pts=sorted(set([*x,*[b for y in (lvals,rvals) for _,b in roots(x,y)]]))
        intervals=[]
        for lo,hi in zip(pts,pts[1:]):
            mid=(lo+hi)/2
            if max(np.interp(mid,x,lvals),np.interp(mid,x,rvals))>=0:
                continue
            i=np.searchsorted(x,mid)
            ok=(r[col].iloc[i-1]=='ok' and r[col].iloc[i]=='ok')
            if intervals and intervals[-1][1]==lo:
                intervals[-1][1]=hi
                intervals[-1][2]&=ok
            else:
                intervals.append([lo,hi,ok])
        for lo,hi,valid in intervals:
            c=(hi+lo)/2
            def edge(at):
                if at in (x[0],x[-1]):
                    return 'censored'
                return u if abs(np.interp(at,x,lvals))<abs(np.interp(at,x,rvals)) else v
            yield dict(key=r.key.iloc[0],method=method,lo=lo,hi=hi,low_metric=edge(lo),
                       high_metric=edge(hi),center=c,width=hi-lo,
                       relative=(hi-lo)/c,valid=int(valid),censored=int(lo==x[0] or hi==x[-1]))


def report(r,cs,bs):
    key=r.key.iloc[0]
    result=dict(r.iloc[0][['key','lk','lj','k','J']])
    result.update(experiments=''.join(k for k,pairs in STAGES.items() if CASES[key] in pairs),
                  source='archive' if key in OLD.values() else 'new',lo=r.x.min(),hi=r.x.max(),
                  points=len(r),unsettled=r.status.eq('unsettled').sum(),weak=(r.strength<WEAK).sum(),
                  low_drive=(r.motor_min_deg<MIN_DEG).sum(),motor_min_deg=r.motor_min_deg.min())
    for name in METRICS+['pair']:
        allrows=[c for c in cs if c['metric']==name]
        hits=[c for c in allrows if c['target']]
        result[name+'_count']=len(allrows)
        if len(hits)==1:
            state=hits[0]['quality']
        elif len(hits)>1:
            state='multiple'
        elif allrows:
            state='opposite_only'
        else:
            # Edge signs suggest where a missing branch might lie, not its existence.
            state='below_or_absent' if r[name].iloc[0]*DIRECTION.get(name,1)>0 else 'above_or_absent'
        result[name+'_quality']=state
        result[name]=hits[0]['x'] if len(hits)==1 else np.nan
        result[name+'_Omega']=hits[0]['Omega'] if len(hits)==1 else np.nan
    usable=[b for b in bs if b['method']=='Fourier' and b['valid'] and not b['censored']]
    for n in ('width','center','relative'):
        result[n]=usable[0][n] if len(usable)==1 else np.nan
    for name in ('spi','s0'):
        result['delta_'+name]=result['fd'+name[1:]]-result[name]
    return result


def main():
    m=pd.read_csv(D/'mass.csv').query('pose==0')
    frames,curves,eq,cr,bi,summary=[],[],[],[],[],[]
    for meta in m.to_dict('records'):
        t=pd.read_csv(D/'trials'/(meta['key']+'.csv'))
        r,g,e=reduce_case(t,meta)
        cs=crossings(r)
        bs=list(bands(r))
        frames.append(r)
        curves.append(g)
        eq.extend(e)
        cr.extend(cs)
        bi.extend(bs)
        summary.append(report(r,cs,bs))
    for data,name in [(pd.concat(frames),'harmonics'),(pd.concat(curves),'gamma'),(eq,'interior'),
                      (cr,'crossings'),(bi,'bistability'),(summary,'conditions')]:
        write(data,name)
    print('Grids',sum(map(len,frames)),'cases',len(summary),flush=True)


if __name__=='__main__':
    main()
