"""Continue convergence checks with a higher cycle cap. Preserve first-pass trials."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import tempfile
import measure as sim


def longer(job):
    return sim.trial(job,max_blocks=48 if job[1] else 64)


def main(workers):
    path=sim.DATA/'extended.csv'
    done=set()
    if path.exists():
        with path.open() as f:
            done={sim.key(r) for r in csv.DictReader(f)}
    jobs=[]
    with (sim.DATA/'trials.csv').open() as f:
        for row in csv.DictReader(f):
            if row['stable']=='0':
                job=sim.key(row)
                # Without a spring, probe a longer time horizon at representative
                # transition points even when the mean continues to wander.
                if job not in done and (job[1]>0 or job[3] in (220,250,290)):
                    jobs.append(job)
    print(len(jobs),'extended convergence checks',flush=True)
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(
            workers,initializer=sim.init,initargs=(sim.build(tmp),)) as pool,path.open('a') as f:
        for i,trial in enumerate(as_completed([pool.submit(longer,j) for j in jobs])):
            r=trial.result()
            if i==0:
                write=csv.DictWriter(f,fieldnames=r.keys(),lineterminator='\n')
                if not done:
                    write.writeheader()
            write.writerow(r)
            f.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=16)
    main(p.parse_args().workers)
