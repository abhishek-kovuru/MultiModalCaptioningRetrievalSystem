"""Train CLIP-style retrieval projections over frozen ViT and GPT-2 vectors."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from train_resnet50_lstm import DEVICE, clip_loss, evaluate

ROOT = Path("vit_gpt2")


def data(split):
    def load(name):
        return torch.load(ROOT/f"{split}_{name}.pt", weights_only=True)
    images, texts, pairs = load("vit"), load("gpt2"), load("pairs")
    assert images["paths"] == texts["paths"] == pairs["paths"]
    x, c = images["features"], texts["features"]
    assert x.shape == (len(pairs["paths"]), 768) and c.shape == (len(x),5,768)
    return x,c


class ViTGPT2(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(nn.LayerNorm(768), nn.Linear(768,256))
        self.text = nn.Sequential(nn.LayerNorm(768), nn.Linear(768,256))
        self.log_scale = nn.Parameter(torch.tensor(math.log(1/0.07)))

    def encode_image(self, x):
        return F.normalize(self.image(x), dim=-1)

    def encode_text(self, c):
        return F.normalize(self.text(c), dim=-1)

    def forward(self, x, c):
        return self.log_scale.exp() * (self.encode_image(x) @ self.encode_text(c).T)


def train(epochs):
    torch.manual_seed(42)
    x,c = data("train")
    val = data("validation")
    model = ViTGPT2().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.001)
    offsets = torch.randint(5,(len(x),))
    history = []
    best = -1
    for epoch in range(epochs):
        model.train()
        total = 0
        for idx in torch.randperm(len(x)).split(128):
            captions = c[idx,(offsets[idx]+epoch)%5]
            optimizer.zero_grad(set_to_none=True)
            loss = clip_loss(model(x[idx].to(DEVICE), captions.to(DEVICE)))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                model.log_scale.clamp_(0, math.log(100))
            total += loss.item()*len(idx)
        metrics = evaluate(model,val)
        row = dict(epoch=epoch+1,loss=round(total/len(x),4),validation=metrics)
        history.append(row)
        print(row)
        if sum(metrics.values()) > best:
            best = sum(metrics.values())
            torch.save(dict(state=model.state_dict(),**row), ROOT/"best.tmp")
            (ROOT/"best.tmp").replace(ROOT/"best.pt")
        (ROOT/"history.json").write_text(json.dumps(history,indent=2))


def test():
    checkpoint = torch.load(ROOT/"best.pt",map_location="cpu",weights_only=True)
    model = ViTGPT2()
    model.load_state_dict(checkpoint["state"])
    metrics = evaluate(model.to(DEVICE),data("test"),include_t2t=True)
    result = dict(best_epoch=checkpoint["epoch"],test_percent=metrics)
    print(result)
    (ROOT/"test.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not args.test_only:
        if args.epochs < 1:
            parser.error("epochs must be positive")
        train(args.epochs)
    test()
