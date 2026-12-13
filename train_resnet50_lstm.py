"""Train the Flickr8k ResNet-50 + LSTM retrieval baseline."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import torch
from torch import nn
import torch.nn.functional as F

OUT = Path('resnet50_lstm')
DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())[:32]


def records(split):
    return [json.loads(line) for line in Path(f'features/{split}/index.jsonl').read_text().splitlines()]


def vocabulary():
    counts = Counter(w for row in records('train') for c in row['captions'] for w in tokens(c))
    words = ['<pad>', '<unk>'] + sorted(w for w,n in counts.items() if n >= 2)
    return {w:i for i,w in enumerate(words)}


def data(split, vocab):
    rows = records(split)
    cache = torch.load(OUT/f'{split}_resnet50.pt', weights_only=True)
    assert cache['paths'] == [r['path'] for r in rows]
    assert len(set(cache['paths'])) == len(rows)
    ids = torch.zeros(len(rows),5,32,dtype=torch.long)
    for i,row in enumerate(rows):
        assert len(row['captions']) == 5
        for j,c in enumerate(row['captions']):
            seq = [vocab.get(w,1) for w in tokens(c)] or [1]
            ids[i,j,:len(seq)] = torch.tensor(seq)
    return cache['features'], ids


class ResNetLSTM(nn.Module):
    """Input images have already passed through the frozen ResNet-50 pool layer."""
    def __init__(self, vocab_size):
        super().__init__()
        self.image = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048,256))
        self.embedding = nn.Embedding(vocab_size, 192, padding_idx=0)
        self.lstm = nn.LSTM(192,256,batch_first=True)
        self.text = nn.Sequential(nn.LayerNorm(256), nn.Linear(256,256))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1/0.07)))

    def encode_image(self, features):
        return F.normalize(self.image(features), dim=-1)

    def encode_text(self, ids):
        states,_ = self.lstm(self.embedding(ids))
        mask = ids.ne(0).unsqueeze(-1)
        pooled = (states * mask).sum(1) / mask.sum(1).clamp_min(1)
        return F.normalize(self.text(pooled), dim=-1)

    def forward(self, features, ids):
        return self.log_scale.exp() * (self.encode_image(features) @ self.encode_text(ids).T)


def clip_loss(logits):
    labels = torch.arange(len(logits),device=logits.device)
    return (F.cross_entropy(logits,labels) + F.cross_entropy(logits.T,labels)) / 2


@torch.no_grad()
def evaluate(model, dataset, include_t2t=False):
    model.eval()
    x,c = dataset
    images = model.encode_image(x.to(DEVICE)).cpu()
    texts = torch.cat([model.encode_text(b.to(DEVICE)).cpu() for b in c.flatten(0,1).split(128)])
    scores = images @ texts.T
    image_ids = torch.arange(len(images))
    caption_ids = image_ids.repeat_interleave(5)
    result = {}
    for name,sim,q,g in [('i2t',scores,image_ids,caption_ids),('t2i',scores.T,caption_ids,image_ids)]:
        hits = g[sim.topk(5).indices] == q[:,None]
        for k in (1,5):
            result[f'{name}_R@{k}'] = round(100 * hits[:,:k].any(1).sum().item()/len(q), 2)
    if include_t2t:
        from retrieval import recall
        vectors = texts.numpy()
        ids = caption_ids.numpy()
        scores = recall(vectors, vectors, ids, ids)
        result.update({f't2t_{k}': v for k,v in scores.items()})
    return result


def train(epochs, model_class=ResNetLSTM, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    vocab = vocabulary()
    x,c = data('train',vocab)
    validation = data('validation',vocab)
    model = model_class(len(vocab)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.001)
    offsets = torch.randint(5,(len(x),))
    best = -1
    history = []
    print(DEVICE, 'vocabulary',len(vocab))
    for epoch in range(epochs):
        model.train()
        total = 0
        for idx in torch.randperm(len(x)).split(128):
            captions = c[idx,(offsets[idx]+epoch)%5]
            optimizer.zero_grad(set_to_none=True)
            loss = clip_loss(model(x[idx].to(DEVICE),captions.to(DEVICE)))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                model.log_scale.clamp_(0,math.log(100))
            total += loss.item()*len(idx)
        metrics = evaluate(model,validation)
        row = dict(epoch=epoch+1,loss=round(total/len(x),4),validation=metrics)
        print(row)
        history.append(row)
        score = sum(metrics.values())
        if score > best:
            best = score
            torch.save(dict(state=model.state_dict(),vocab=vocab,**row),out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2))


def test(model_class=ResNetLSTM, out=OUT):
    checkpoint = torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    vocab = checkpoint['vocab']
    model = model_class(len(vocab))
    model.load_state_dict(checkpoint['state'])
    metrics = evaluate(model.to(DEVICE),data('test',vocab),include_t2t=True)
    result = dict(best_epoch=checkpoint['epoch'],test_percent=metrics)
    print(result)
    (out/'test.json').write_text(json.dumps(result,indent=2))


def main(model_class=ResNetLSTM, out=OUT):
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--test-only',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not args.test_only:
        if args.epochs < 1:
            parser.error('epochs must be positive')
        train(args.epochs, model_class, out)
    test(model_class, out)


if __name__ == '__main__':
    main()
