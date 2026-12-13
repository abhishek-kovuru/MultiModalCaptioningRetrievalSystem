import hashlib, io, json, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

@torch.inference_mode()
def extract(wait=False):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    print(device, dtype)
    processor = CLIPProcessor.from_pretrained("clip", local_files_only=True, use_fast=False)
    model = CLIPModel.from_pretrained("clip", local_files_only=True).eval().to(device, dtype)
    def normalize(x):
        return torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()
    for split, count in [('test',1000),('validation',1000),('train',6000)]:
        expected = 2 if split == 'train' else 1
        while True:
            files = sorted(Path("flickr8k/data").glob(split+"-*.parquet"))
            if len(files) == expected:
                break
            if not wait:
                raise FileNotFoundError(f"Missing {split} shards. Run download.py first.")
            time.sleep(10)
        for file in files:
            metadata = Path("flickr8k/.cache/huggingface/download/data") / (file.name+".metadata")
            if metadata.exists():
                digest = metadata.read_text().splitlines()[1]
                with file.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                        raise ValueError(f"Checksum failed for {file}")
                print("Verified",file)
        start = time.monotonic()
        images, texts, index = [], [], []
        for file in files:
            offset = 0
            for batch in pq.ParquetFile(file).iter_batches(batch_size=32):
                pixels, captions = [], []
                for row in batch.to_pylist():
                    img = row["image"]
                    pixels.append(Image.open(io.BytesIO(img["bytes"])).convert("RGB"))
                    caps = [row[f"caption_{i}"] for i in range(5)]
                    captions.extend(caps)
                    index.append(dict(id=len(index),file=str(file),row=offset,path=img["path"],captions=caps))
                    offset += 1
                inputs = processor(images=pixels, text=captions, padding=True, truncation=True,
                                   max_length=77, return_tensors="pt")
                images.append(normalize(model.get_image_features(inputs.pixel_values.to(device,dtype))))
                texts.append(normalize(model.get_text_features(input_ids=inputs.input_ids.to(device),
                    attention_mask=inputs.attention_mask.to(device))).reshape(-1,5,512))
                if len(images)%10 == 1:
                    print(split,len(index),round(time.monotonic()-start,1))
        assert len(index)==count
        dest = Path("features") / split
        dest.mkdir(parents=True,exist_ok=True)
        for name, chunks, shape in [('image',images,(count,512)),('text',texts,(count,5,512))]:
            x = np.concatenate(chunks)
            assert x.shape == shape and np.allclose(np.linalg.norm(x,axis=-1),1,atol=1e-5)
            np.save(dest / (name+'.npy'),x)
        with (dest/'index.jsonl').open('w') as f:
            for item in index:
                print(json.dumps(item),file=f)
        print(split,'saved',count)

if __name__ == "__main__":
    extract()
