"""Longer integrations for slowly decaying free oscillations at small drive."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import tempfile
import sweep as sw


def longer(job):
    return sw.measure(job,blocks=160)


def run(workers):
    path=sw.DATA/'extended.csv'
    done=set()
    if path.exists():
        with path.open() as f:
            done={sw.key(r) for r in csv.DictReader(f)}
    with (sw.DATA/'measurements.csv').open() as f:
        jobs=[sw.key(r) for r in csv.DictReader(f) if r['A']=='3' and r['converged']=='0'
              and sw.key(r) not in done]
    print(len(jobs),'extended trials',flush=True)
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(
            workers,initializer=sw.init,initargs=(sw.build(tmp),)) as pool,path.open('a') as f:
        for i,row in enumerate(pool.map(longer,jobs)):
            if i==0:
                writer=csv.DictWriter(f,fieldnames=row.keys(),lineterminator='\n')
                if not done:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=16)
    run(parser.parse_args().workers)
