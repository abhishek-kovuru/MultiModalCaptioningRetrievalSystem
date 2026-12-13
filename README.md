# Flickr8k image and text retrieval

Compare four retrieval systems on the same 1,000 test images and 5,000 captions. Pretrained CLIP leads all six metrics. Among the three systems trained on Flickr8k, ViT-B/16 + GPT-2 Small leads image-to-text retrieval. Attention pooling leads text-to-text R@1 and mean pooling leads text-to-text R@5.

![Flickr8k test recall for all four models](flickr8k_retrieval.png)

[Functional guide](docs/functional-guide.md) · [Word copy](docs/Flickr8k-Functional-Guide.docx) · [Reference scores](#reference-test-results) · [Four-model workflow diagram](flickr8k_flow_week1.png) · [Evaluate an existing run](#evaluate-an-existing-run)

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

**Run these commands in order on a fresh clone.** Stop after `python retrieval.py` if you only want the pretrained CLIP results. After indexing, the two ResNet runs share one feature cache. The ViT experiment has its own preparation steps. Each training command automatically tests its best checkpoint.

```bash
python download.py
python extract.py
python verify.py
python retrieval.py
python prepare_resnet.py
python train_resnet50_lstm.py --epochs 15
python train_resnet50_lstm_attention.py --epochs 15
python download_vit_gpt2.py
python prepare_vit_gpt2.py
python verify_vit_gpt2.py
python train_vit_gpt2.py --epochs 15
```

| Command | What happens | What to check |
|---|---|---|
| `python download.py` | Hugging Face downloads pinned revisions of [Flickr8k](https://huggingface.co/datasets/jxie/flickr8k) and [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32). | Four Parquet files in `flickr8k/data/` and the model, tokenizer and processor in `clip/`. |
| `python extract.py` | Reads image bytes and all five captions directly from Parquet. Encodes each split using the local CLIP model. | Each split under `features/` has `image.npy`, `text.npy` and `index.jsonl`. |
| `python verify.py` | Checks row alignment, shapes, data types and unit norms. Compares matched and shuffled caption scores. | All three splits print without an assertion error. The first similarity should exceed the second. |
| `python retrieval.py` | Ranks test images and captions using saved CLIP vectors. | Prints percentages and writes [CLIP results](features/test/recall_percent.json). |
| `python prepare_resnet.py` | Torchvision downloads ImageNet ResNet-50 V2 weights on first use if absent. It caches 2,048-dimensional image features. | One `resnet50_lstm/<split>_resnet50.pt` file per split. |
| `python train_resnet50_lstm.py --epochs 15` | Trains for 15 epochs, selects the best validation checkpoint and evaluates it on the test split. | See `resnet50_lstm/best.pt`, [validation history](resnet50_lstm/history.json) and [test results](resnet50_lstm/test.json). |

The repository includes reference results. Downloads, embeddings and checkpoints are generated locally. No manual image extraction is needed. ResNet-50 + LSTM uses the caption text and image order from the index files created by `extract.py`. Its image features come directly from ResNet-50.

## Evaluate an existing run

From the project root, reactivate your environment in each new terminal. With the saved features and checkpoint present, run any evaluation independently.

```bash
source .venv/bin/activate
python retrieval.py
python train_resnet50_lstm.py --test-only
python train_resnet50_lstm_attention.py --test-only
python train_vit_gpt2.py --test-only
python render_results.py
```

CLIP needs its test arrays and index. Both LSTM variants read `resnet50_lstm/test_resnet50.pt` and `features/test/index.jsonl`. ViT + GPT-2 reads the three test caches in `vit_gpt2/`. Each trained model loads its own `best.pt`. Training without `--test-only` replaces its checkpoint and history.

| Architecture | Results | Validation history | Selected epoch |
|---|---|---|---:|
| Pretrained CLIP ViT-B/32 | [Report](features/test/recall_percent.json) | Pretrained | — |
| ResNet-50 + LSTM (mean pooling) | [Report](resnet50_lstm/test.json) | [History](resnet50_lstm/history.json) | 11 |
| ResNet-50 + LSTM (attention pooling) | [Report](resnet50_lstm_attention/test.json) | [History](resnet50_lstm_attention/history.json) | 11 |
| ViT-B/16 + GPT-2 Small | [Report](vit_gpt2/test.json) | [History](vit_gpt2/history.json) | 15 |

Run `python render_results.py` to rebuild the comparison from those four reports without loading any weights. The renderer uses Arial or DejaVu Sans.

## Reference test results

| Model | Image → Text R@1 | R@5 | Text → Image R@1 | R@5 | Text → Text R@1 | R@5 |
|---|---:|---:|---:|---:|---:|---:|
| CLIP ViT-B/32 | 70.90% | 91.90% | 53.66% | 80.72% | 57.62% | 78.52% |
| ResNet-50 + LSTM (mean pooling) | 22.20% | 50.30% | 16.04% | 40.06% | 42.92% | 67.40% |
| ResNet-50 + LSTM (attention pooling) | 23.80% | 49.20% | 16.92% | 42.20% | 43.76% | 67.34% |
| ViT-B/16 + GPT-2 Small | 25.50% | 56.30% | 15.68% | 41.08% | 33.22% | 58.64% |

Hardware, numerical precision and training randomness can affect scores. CLIP extraction uses half precision on Apple MPS or float32 on CPU. ResNet-50 + LSTM selects CUDA, MPS or CPU in that order.

| Split | Images | Captions | Purpose |
|---|---:|---:|---|
| Train | 6,000 | 30,000 | Build the LSTM vocabulary and train the three retrieval models |
| Validation | 1,000 | 5,000 | Choose the checkpoint with the highest sum of image-to-text and text-to-image R@1 and R@5 |
| Test | 1,000 | 5,000 | Evaluate all four models using test queries and a test gallery |

**Recall@K** is the percentage of queries with at least one relevant result among the top K by cosine similarity. Each image has five correct captions. Each caption has one correct image. For text-to-text retrieval the query is excluded and the other four captions for that image count as matches. Image-to-image recall is `null` because Flickr8k provides no similarity labels for distinct images.

## Troubleshooting

- **Interrupted download or missing shards** — Run `python download.py` again. Check that the four Parquet files are present before restarting extraction.
- **Missing index or NumPy files** — Run `python extract.py` followed by `python verify.py`.
- **Missing ResNet features or checkpoint** — Run `python prepare_resnet.py` and then `python train_resnet50_lstm.py --epochs 15` for the first training run.
- **Changed ResNet weights or preprocessing** — Move the old `resnet50_lstm/*_resnet50.pt` caches aside and regenerate them before retraining.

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

## ResNet-50 + LSTM training details

Training learns a 256-dimensional image projection, word embeddings, a unidirectional LSTM with masked mean pooling, a text projection and a temperature. The vocabulary includes words occurring at least twice in training. Captions are lowercased and truncated to 32 tokens. Both towers produce unit vectors. Each batch contains up to 128 distinct images, with one rotating caption per image. The loss averages image-to-text and text-to-image cross-entropy over the scaled cosine similarity matrix.

The checkpoint stores the trainable weights and vocabulary. Use the same frozen ResNet-50 for new images.

The optional four-model diagram script `python render_flow.py` uses macOS Arial fonts. Evaluation works independently of figure rendering.

## ResNet-50 + LSTM with attention pooling

After the indexing and ResNet preparation steps above, run `python train_resnet50_lstm_attention.py --epochs 15`. The model trains from scratch on the same frozen ResNet features in `resnet50_lstm/`. It does not require ResNet-50 + LSTM's checkpoint. To evaluate an existing `resnet50_lstm_attention/best.pt`, run `python train_resnet50_lstm_attention.py --test-only`.

The attention variant replaces mean pooling with learned attention over the LSTM states. A 128-unit tanh layer and a scalar projection score each token. A masked softmax assigns zero weight to padding. The weighted sum feeds the same text projection and symmetric contrastive loss as ResNet-50 + LSTM. The caption embedding is independent of the candidate image.

The [validation history](resnet50_lstm_attention/history.json) selected epoch 11 of 15 by summed cross-modal recall. On the [test split](resnet50_lstm_attention/test.json), R@1 and R@5 were 23.80% and 49.20% for image-to-text, 16.92% and 42.20% for text-to-image, and 43.76% and 67.34% for text-to-text.

## ViT-B/16 + GPT-2 Small

Use the existing Flickr8k shards and split indices generated by `download.py` and `extract.py`. With the environment active, run from the project root.

```bash
python download_vit_gpt2.py
python prepare_vit_gpt2.py
python verify_vit_gpt2.py
python train_vit_gpt2.py --epochs 15
```

The downloader pins Hugging Face revisions for Google ViT-B/16 at 224 pixels and OpenAI GPT-2 Small. Preparation reads all five captions for each image. Files under `vit_gpt2/` use the same row order as `features/{split}/index.jsonl`. For each split with N images, load the following local files with `torch.load(path, weights_only=True)`.

| File | Fields |
|---|---|
| `{split}_pairs.pt` | Image paths, GPT-2 input IDs and boolean attention masks of shape [N, 5, L]. The longest sequence sets L separately for each split. |
| `{split}_vit.pt` | Paths and [N, 768] frozen ViT final CLS vectors. |
| `{split}_gpt2.pt` | Paths and [N, 5, 768] frozen GPT-2 final hidden states at the last non-padding token. |

For tokens alone run `python prepare_vit_gpt2.py --stage pairs` followed by `python verify_vit_gpt2.py --pairs-only`. Resume feature extraction with `--stage images` or `--stage text` after preparing pairs. Verification decodes every caption against the source Parquet files, checks split and row alignment, and validates the cached vectors.

This is a retrieval experiment. GPT-2 encodes captions without generating new text. Training fits two layer-normalized 768-to-256 projections and a temperature using symmetric CLIP loss. It rotates captions over 15 epochs, selects by validation cross-modal recall and saves `vit_gpt2/best.pt`. Re-evaluate using `python train_vit_gpt2.py --test-only` with the test caches present. The independent pretrained encoders require these learned projections before cross-modal ranking.
