# Flickr8k CLIP embeddings

Run from the project root with Python, huggingface_hub, torch, transformers 4.57.6, Pillow, NumPy and PyArrow. Run `python3 download.py` to fetch jxie/flickr8k and openai/clip-vit-base-patch32, then `python3 extract.py` for offline extraction. The script uses half precision on Apple MPS and float32 on CPU. Outputs are L2-normalized float32 projected embeddings.

Each directory under features (train, validation, test) has image.npy [N,512], text.npy [N,5,512] and index.jsonl. Row i counts from zero within the split. Caption j matches text[i,j]. The index gives the source Parquet file and zero-based row containing the image bytes.

```python
import json
import numpy as np
from pathlib import Path

split = Path("features/test")
images = np.load(split / "image.npy")
texts = np.load(split / "text.npy")
records = [json.loads(line) for line in (split / "index.jsonl").read_text().splitlines()]
print(records[0]["captions"][0])
scores = images @ texts[0, 0]
for i in scores.argsort()[-5:][::-1]:
    print(i, scores[i], records[i]["path"])
```

## Model 1 — ResNet-50 and LSTM with symmetric CLIP loss

Run from this directory. The project uses a local virtual environment with system packages enabled. A fresh environment needs torch, torchvision, Pillow, pyarrow and numpy. The existing Flickr8k Parquet files and index.jsonl files are required. The CLIP vectors are never used as training inputs.

```bash
.venv/bin/python prepare_resnet.py
.venv/bin/python train_model1.py --epochs 10
.venv/bin/python train_model1.py --test-only
```

The first command caches 2,048-dimensional pooled features from frozen torchvision ResNet-50 IMAGENET1K_V2 with its standard image transform. The cache is keyed by split and checked against the image paths. Remove the corresponding cache files before changing preprocessing or weights.

Training learns a 256-dimensional image projection, word embeddings, a unidirectional LSTM with masked mean pooling, a text projection and a temperature. The vocabulary includes words occurring at least twice in training. Captions are lowercased and truncated to 32 tokens. Both towers produce unit vectors. Each batch contains up to 128 distinct images, with one rotating caption per image. The loss averages image-to-text and text-to-image cross-entropy over the scaled cosine similarity matrix.

Training starts from scratch for the trainable layers and replaces model1/best.pt and the run metrics. The checkpoint stores the trainable model state and vocabulary. Use the same pretrained ResNet for new images. The best epoch maximizes the sum of validation R@1 and R@5 in both directions. Evaluation ranks all five captions per image against the full split. See model1/history.json for validation percentages and model1/test.json for held-out results.

## Retrieval evaluation

Install the tested dependencies with `python -m pip install -r requirements.txt`. After extracting features, run `python verify.py` and `python retrieval.py`. Both models rank test queries against the test gallery. Text-to-text retrieval excludes the query and accepts any other caption of the same image. Image-to-image recall is undefined because the split has no labeled matches between distinct images.

![Test recall](flickr8k_retrieval.png)

![Model and evaluation workflow](flickr8k_flow_week1.png)

The rendering scripts use macOS Arial fonts. Downloaded data, embeddings and checkpoints are generated locally.
