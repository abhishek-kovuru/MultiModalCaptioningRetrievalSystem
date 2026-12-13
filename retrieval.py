"""Flickr8k test recall. A hit means any top-k result shares the query image ID."""
from pathlib import Path
import json
import numpy as np

def recall(q, gallery, qids, gids):
    scores = q @ gallery.T
    if q is gallery:
        np.fill_diagonal(scores, -np.inf)
        if len(np.unique(qids)) == len(qids):
            return None  # No labeled positives after self-exclusion
    top = np.argsort(-scores, axis=1, kind='stable')[:, :5]
    matches = gids[top] == qids[:, None]
    return {f'R@{k}':round(100 * int(matches[:, :k].any(axis=1).sum()) / len(q), 2)
            for k in (1, 5)}

if __name__ == '__main__':
    root = Path(__file__).resolve().parent / 'features/test'
    images = np.load(root/'image.npy')
    captions = np.load(root/'text.npy')
    ids = np.array([json.loads(line)['path'] for line in (root/'index.jsonl').read_text().splitlines()])
    assert len(np.unique(ids)) == len(ids) == len(images) == len(captions) == 1000
    assert captions.shape == (1000,5,512)
    data = {'image': (images, ids), 'text': (captions.reshape(-1,512), ids.repeat(5))}
    results = {}
    for a,(q,qi) in data.items():
        for b,(g,gi) in data.items():
            results[f'{a}_to_{b}'] = recall(q,g,qi,gi)
    output = json.dumps(results,indent=2)
    print(output)
    (root/'recall_percent.json').write_text(output+'\n')
