"""Grid and quality rules fixed independently of the measured crossings."""
from pathlib import Path
from itertools import product
import sys

HERE=Path(__file__).resolve().parent
D=HERE/'data'
PREV=HERE.parent/'physical_parameter_sweep'
sys.path.insert(0,str(PREV))
K0=.03
A=[.1,.2,.25,.5,.75,1,1.25,1.5,2,3,4]
B=[1,1.1,1.25,1.5,2,3,4,5,10]
C=[1,1.1,1.25,1.5,2,2.5,3,4,5,10]
DK=[.25,.5,.75,1,1.25,1.5,2,3,4]
DJ=[1,1.25,1.5,2,3,4]
STAGES={'A':[(k,1) for k in A],'C':[(v,v) for v in C],
        'B':[(1,j) for j in B],'D':list(product(DK,DJ))}
CLOSED=[(1,1),(.5,1),(2,1),(1,2),(1,3),(1.5,1.5),(2,2),(3,3),(5,5)]
WEAK=1e-4
MIN_DEG=4
LOCAL=(.75,1.5,1,1.5)
METRICS=['a1','spi','s0','fdpi','fd0']
DIRECTION=dict(a1=1,spi=-1,s0=1,fdpi=-1,fd0=1)


def tag(k,j):
    return f'k{k:g}_j{j:g}'


CASES={tag(*pair):pair for pairs in STAGES.values() for pair in pairs}
OLD={('base' if j==1 else f'j{j:g}'):tag(1,j) for j in B if j!=4}
