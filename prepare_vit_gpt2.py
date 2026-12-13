"""Prepare Flickr8k pairs and frozen ViT/GPT-2 representations for retrieval."""
import io
import json
from pathlib import Path

import torch
from PIL import Image
import pyarrow.parquet as pq
from transformers import GPT2Model, GPT2TokenizerFast, ViTImageProcessor, ViTModel

ROOT = Path("vit_gpt2")
VIT = ROOT / "weights/vit"
GPT = ROOT / "weights/gpt2"
SIZES = {"train": 6000, "validation": 1000, "test": 1000}
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def save(obj, path):
    torch.save(obj, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def prepare_pairs():
    tokenizer = GPT2TokenizerFast.from_pretrained(GPT, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    seen = set()
    for split, n in SIZES.items():
        rows = [json.loads(line) for line in Path(f"features/{split}/index.jsonl").read_text().splitlines()]
        names = [r["path"] for r in rows]
        assert len(rows) == len(set(names)) == n and seen.isdisjoint(names)
        seen.update(names)
        assert all(r["id"] == i and len(r["captions"]) == 5 for i,r in enumerate(rows))
        texts = [c.strip() for row in rows for c in row["captions"]]
        assert all(texts)
        enc = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        assert enc.input_ids.shape[1] <= 1024
        pairs = dict(paths=names, input_ids=enc.input_ids.reshape(n,5,-1),
                     attention_mask=enc.attention_mask.bool().reshape(n,5,-1))
        save(pairs, ROOT/f"{split}_pairs.pt")
        print(split, "tokenized", pairs["input_ids"].shape)


@torch.inference_mode()
def prepare_images():
    processor = ViTImageProcessor.from_pretrained(VIT, local_files_only=True)
    model = ViTModel.from_pretrained(VIT, add_pooling_layer=False, local_files_only=True).eval().to(DEVICE)
    for split,n in SIZES.items():
        pairs = torch.load(ROOT/f"{split}_pairs.pt", weights_only=True)
        chunks = []
        offset = 0
        for file in sorted(Path("flickr8k/data").glob(split+"-*.parquet")):
            for batch in pq.ParquetFile(file).iter_batches(batch_size=32):
                images = []
                for row in batch.to_pylist():
                    assert row["image"]["path"] == pairs["paths"][offset]
                    with Image.open(io.BytesIO(row["image"]["bytes"])) as im:
                        images.append(im.convert("RGB"))
                    offset += 1
                pixels = processor(images=images, return_tensors="pt").pixel_values
                chunks.append(model(pixels.to(DEVICE)).last_hidden_state[:,0].cpu().contiguous())
                if len(chunks)%32 == 1:
                    print(split, "ViT", offset)
        features = torch.cat(chunks)
        assert features.shape == (n,768) and torch.isfinite(features).all()
        save(dict(features=features,paths=pairs["paths"]),ROOT/f"{split}_vit.pt")


@torch.inference_mode()
def prepare_text():
    model = GPT2Model.from_pretrained(GPT, local_files_only=True).eval().to(DEVICE)
    for split,n in SIZES.items():
        pairs = torch.load(ROOT/f"{split}_pairs.pt", weights_only=True)
        ids = pairs["input_ids"].flatten(0,1)
        mask = pairs["attention_mask"].flatten(0,1)
        chunks = []
        for x,m in zip(ids.split(64),mask.split(64)):
            length = m.sum(1)
            # Causal attention exposes all preceding words at the last real token.
            states = model(input_ids=x.to(DEVICE), attention_mask=m.long().to(DEVICE),
                           use_cache=False).last_hidden_state
            chunks.append(states[torch.arange(len(x),device=DEVICE), (length-1).to(DEVICE)].cpu())
            if len(chunks)%100 == 1:
                print(split, "GPT-2 batch", len(chunks))
        features = torch.cat(chunks).reshape(n,5,768)
        assert torch.isfinite(features).all()
        save(dict(features=features,paths=pairs["paths"]),ROOT/f"{split}_gpt2.pt")
        print(split,"ready",features.shape)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all","pairs","images","text"], default="all")
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    print(DEVICE)
    for name,fn in [("pairs",prepare_pairs),("images",prepare_images),("text",prepare_text)]:
        if stage in ("all",name):
            fn()
