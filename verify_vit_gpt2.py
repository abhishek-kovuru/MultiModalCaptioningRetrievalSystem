"""Verify caption order, token masks, image links and optional feature caches."""
import argparse
from pathlib import Path
import torch
import pyarrow.parquet as pq
from transformers import GPT2TokenizerFast
from prepare_vit_gpt2 import ROOT, GPT, SIZES
from train_vit_gpt2 import data


def verify(pairs_only):
    tokenizer = GPT2TokenizerFast.from_pretrained(GPT,local_files_only=True)
    seen = set()
    for split,n in SIZES.items():
        pairs = torch.load(ROOT/f"{split}_pairs.pt",weights_only=True)
        ids,mask = pairs["input_ids"],pairs["attention_mask"]
        assert ids.shape == mask.shape and ids.shape[:2] == (n,5)
        assert mask.any(-1).all() and not (mask[:,:,1:] & ~mask[:,:,:-1]).any()
        assert ids[~mask].eq(tokenizer.eos_token_id).all()
        i = 0
        for file in sorted(Path("flickr8k/data").glob(split+"-*.parquet")):
            for batch in pq.ParquetFile(file).iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    name = row["image"]["path"]
                    assert name == pairs["paths"][i] and name not in seen
                    seen.add(name)
                    for j in range(5):
                        text = tokenizer.decode(ids[i,j][mask[i,j]].tolist(), clean_up_tokenization_spaces=False)
                        assert text == row[f"caption_{j}"].strip()
                    i += 1
        assert i == n
        if not pairs_only:
            for x in data(split):
                assert torch.isfinite(x).all() and x.norm(dim=-1).min()>0
                assert x.float().std(dim=0).mean()>0
        print(split, n, "images,", n*5, "captions verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-only",action="store_true")
    verify(parser.parse_args().pairs_only)
