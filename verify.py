from pathlib import Path
import json
import numpy as np

for split,n in [('test',1000),('validation',1000),('train',6000)]:
    path = Path("features") / split
    x,y = [np.load(path / (name+'.npy')) for name in ('image','text')]
    rows = [json.loads(line) for line in (path/'index.jsonl').read_text().splitlines()]
    assert len(rows)==n and all(r['id']==i and len(r['captions'])==5 for i,r in enumerate(rows))
    assert x.shape==(n,512) and y.shape==(n,5,512)
    for a in (x,y):
        assert a.dtype==np.float32 and np.allclose(np.linalg.norm(a,axis=-1),1,atol=1e-5)
    paired = np.einsum('ij,ikj->ik',x,y).mean()
    shuffled = np.einsum('ij,ikj->ik',np.roll(x,1,axis=0),y).mean()
    print(split,x.shape,y.shape,paired,shuffled)
    assert paired > shuffled
