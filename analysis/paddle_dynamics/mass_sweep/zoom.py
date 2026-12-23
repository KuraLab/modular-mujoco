"""A second refinement pass at 0.01 around the 40 degree extrema."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import tempfile
import numpy as np
import sweep as sw


def jobs():
    groups = defaultdict(dict)
    with (sw.DATA/'measurements.csv').open() as f:
        for r in csv.DictReader(f):
            if r['A']=='40':
                *group,x = sw.key(r)
                groups[tuple(group)][x] = r
    assert len(groups)==84
    for group,rows in groups.items():
        assert set(range(200,351,2)) <= rows.keys()
        x = np.array(sorted(rows))
        ok = np.array([int(rows[p]['converged']) for p in x],bool)
        interesting = set()
        for name in ('paddle','total','motor'):
            if name!='paddle' and group[0]=='C':
                continue
            gains = np.array([float(rows[p][name+'_gain']) for p in x])
            j = np.argmax(np.where(ok,gains,-np.inf))
            if 0<j<len(x)-1 and ok[j-1:j+2].all():
                interesting.add(x[j])
            y = np.unwrap(np.radians([float(rows[p][name+'_phase']) for p in x]))
            slopes = np.where(ok[1:]&ok[:-1],abs(np.diff(y)/np.diff(x)),0)
            if slopes.max()>np.radians(.5):
                i = slopes.argmax()
                interesting.update(x[i:i+2])
        if group[1]>=30:
            interesting.add(round(250*np.sqrt(group[2])))
        targets = {p for v in interesting for p in range(v-5,v+6) if 50<=p<=600}
        for p in sorted(targets-rows.keys()):
            yield (*group,p)


def run(workers):
    path=sw.DATA/'zoom.csv'
    done=set()
    if path.exists():
        with path.open() as f:
            done={sw.key(r) for r in csv.DictReader(f)}
    todo=[j for j in jobs() if j not in done]
    np.random.default_rng(1).shuffle(todo)
    print(len(todo),'additional points',flush=True)
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(
            workers,initializer=sw.init,initargs=(sw.build(tmp),)) as pool,path.open('a') as f:
        for i,row in enumerate(pool.map(sw.measure,todo)):
            if i==0:
                writer=csv.DictWriter(f,fieldnames=row.keys(),lineterminator='\n')
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            if i%25==0:
                f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=12)
    run(p.parse_args().workers)
