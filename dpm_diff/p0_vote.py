from collections import Counter
import numpy as np

def p4(y):
    out=np.empty_like(y);stats=Counter()
    for start in range(0,len(y),4):
        part=y[start:start+4];counts=Counter(map(int,part));maximum=max(counts.values())
        winner=next(int(v) for v in part if counts[int(v)]==maximum)
        out[start:start+len(part)]=winner
        stats['patches']+=1;stats['mixed']+=len(counts)>1
        stats['tie_2_2']+=len(part)==4 and sorted(counts.values())==[2,2]
        stats['tail']+=len(part)<4
    return out,stats
