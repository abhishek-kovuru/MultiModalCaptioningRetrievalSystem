# Flickr8k image and text retrieval

Compare pretrained **CLIP ViT-B/32** with **Model 1**, a frozen ResNet-50 and a trainable LSTM aligned using symmetric CLIP contrastive loss. Both models rank images and captions from the same held-out test split.

[Functional guide](docs/functional-guide.md) · [Word copy](docs/Flickr8k-Functional-Guide.docx) · [Reference scores](#reference-test-results) · [Workflow diagram](flickr8k_flow_week1.png) · [Evaluate an existing run](#evaluate-an-existing-run)

## 1. Set up the project

You need Git, access to this private repository, Python and an internet connection for the initial downloads. The reference run used Python 3.15 on Apple Silicon. Allow several GB of free space for dependencies, data, weights and features.

Run these commands in a macOS or Linux terminal. If you already have the project, open its root directory and skip the first two lines. Reuse an existing virtual environment if you have one.

```bash
git clone https://github.com/abhishek-kovuru/MultiModalCaptioningRetrievalSystem.git
cd MultiModalCaptioningRetrievalSystem
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for creation and activation. Run all subsequent commands from the repository root with the environment active.

## 2. Download, train and evaluate

**Run these commands in order on a fresh clone.** Stop after `python retrieval.py` if you only want the pretrained CLIP results. The last command trains Model 1 and automatically tests its best checkpoint.

```bash
python download.py
python extract.py
python verify.py
python retrieval.py
python prepare_resnet.py
python train_model1.py --epochs 10
```

| Command | What happens | What to check |
|---|---|---|
| `python download.py` | Hugging Face downloads pinned revisions of [Flickr8k](https://huggingface.co/datasets/jxie/flickr8k) and [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32). | Four Parquet files in `flickr8k/data/` and the model, tokenizer and processor in `clip/`. |
| `python extract.py` | Reads image bytes and all five captions directly from Parquet. Encodes each split using the local CLIP model. | Each split under `features/` has `image.npy`, `text.npy` and `index.jsonl`. |
| `python verify.py` | Checks row alignment, shapes, data types and unit norms. Compares matched and shuffled caption scores. | All three splits print without an assertion error. The first similarity should exceed the second. |
| `python retrieval.py` | Ranks test images and captions using saved CLIP vectors. | Prints percentages and writes [CLIP results](features/test/recall_percent.json). |
| `python prepare_resnet.py` | Torchvision downloads ImageNet ResNet-50 V2 weights on first use if absent. It caches 2,048-dimensional image features. | One `model1/<split>_resnet50.pt` file per split. |
| `python train_model1.py --epochs 10` | Trains for 10 epochs, selects the best validation checkpoint and evaluates it on the test split. | See `model1/best.pt`, [validation history](model1/history.json) and [test results](model1/test.json). |

The repository includes reference results. Downloads, embeddings and checkpoints are generated locally. No manual image extraction is needed. Model 1 uses the caption text and image order from the index files created by `extract.py`. Its image features come directly from ResNet-50.

## Evaluate an existing run

From the project root, reactivate your environment in each new terminal. With the saved features and checkpoint present, run either evaluation independently.

```bash
source .venv/bin/activate
python retrieval.py
python train_model1.py --test-only
```

The first command requires the CLIP test arrays and index. The second requires `model1/best.pt`, `model1/test_resnet50.pt` and `features/test/index.jsonl`. Both print fresh results and update their JSON files. Running training again without `--test-only` starts a new run and replaces the checkpoint and history.

## Reference test results

| Model | Image → Text R@1 | R@5 | Text → Image R@1 | R@5 | Text → Text R@1 | R@5 |
|---|---:|---:|---:|---:|---:|---:|
| CLIP ViT-B/32 | 70.90% | 91.90% | 53.66% | 80.72% | 57.62% | 78.52% |
| ResNet-50 + LSTM | 22.30% | 49.40% | 16.44% | 40.82% | 42.52% | 67.10% |

The reference run selected epoch 10. Hardware, numerical precision and training randomness can affect scores. CLIP extraction uses half precision on Apple MPS or float32 on CPU. Model 1 selects CUDA, MPS or CPU in that order.

| Split | Images | Captions | Purpose |
|---|---:|---:|---|
| Train | 6,000 | 30,000 | Build the vocabulary and train Model 1 |
| Validation | 1,000 | 5,000 | Choose the checkpoint with the highest sum of image-to-text and text-to-image R@1 and R@5 |
| Test | 1,000 | 5,000 | Evaluate both models using test queries and a test gallery |

**Recall@K** is the percentage of queries with at least one relevant result among the top K by cosine similarity. Each image has five correct captions. Each caption has one correct image. For text-to-text retrieval the query is excluded and the other four captions for that image count as matches. Image-to-image recall is `null` because Flickr8k provides no similarity labels for distinct images.

## Troubleshooting

- **Interrupted download or missing shards** — Run `python download.py` again. Check that the four Parquet files are present before restarting extraction.
- **Missing index or NumPy files** — Run `python extract.py` followed by `python verify.py`.
- **Missing ResNet features or checkpoint** — Run `python prepare_resnet.py` and then `python train_model1.py --epochs 10` for the first training run.
- **Changed ResNet weights or preprocessing** — Move the old `model1/*_resnet50.pt` caches aside and regenerate them before retraining.

## Example lookup using CLIP embeddings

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

## Model 1 training details

Training learns a 256-dimensional image projection, word embeddings, a unidirectional LSTM with masked mean pooling, a text projection and a temperature. The vocabulary includes words occurring at least twice in training. Captions are lowercased and truncated to 32 tokens. Both towers produce unit vectors. Each batch contains up to 128 distinct images, with one rotating caption per image. The loss averages image-to-text and text-to-image cross-entropy over the scaled cosine similarity matrix.

The checkpoint stores the trainable weights and vocabulary. Use the same frozen ResNet-50 for new images.

The optional figure scripts `python render_results.py` and `python render_flow.py` use macOS Arial fonts. Evaluation works independently of figure rendering.
