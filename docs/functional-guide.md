# Flickr8k multimodal retrieval

Given an image or a caption, which existing items describe the same scene? This project compares a pretrained CLIP model with a ResNet-50 and LSTM model trained on Flickr8k. The scripts rank existing items and report retrieval scores. They do not generate new captions or serve a live search application.

## What a successful search looks like

| Query | Search collection | What counts as a match |
| --- | --- | --- |
| One image | 5,000 test captions | Any of its five captions |
| One caption | 1,000 test images | Its original photograph |
| One caption | 4,999 other captions | Any of the four others for its photograph |

An encoder converts an input into a vector of numbers called an embedding. Each model learns a common coordinate system for images and words. A high similarity score means the model considers the two inputs closely related. The dataset identifies which results count as correct.

## Two independent ways to rank the same items

| Property | Pretrained CLIP | Model 1 |
| --- | --- | --- |
| Image encoder | Vision Transformer | Frozen ResNet-50 |
| Text encoder | Text Transformer | Trainable LSTM |
| Joint embedding | 512 values per item | 256 values per item |
| Flickr8k training | None | 10 epochs in the reference run |
| Input shared between pipelines | Original images and captions | Same data and index order |

The models answer the same queries independently. Model 1 borrows CLIP’s training objective. It never consumes CLIP vectors or uses CLIP as a teacher. Compare their rankings and recall scores rather than combining vectors from the two spaces.

## How to use this guide

The next sections follow one example from download through ranking, explain how both encoders learn, and show how to reproduce the reported scores. The repository README contains installation details and the project diagram in flickr8k_flow_week1.png shows both paths.

# Data and the pretrained CLIP baseline

## How images stay connected to captions

download.py fetches fixed Hugging Face revisions of jxie/flickr8k and openai/clip-vit-base-patch32. The four Parquet files in flickr8k/data contain image bytes and five caption fields per row. The clip directory holds the model weights and preprocessing files.

| Split | Images | Captions | Use |
| --- | --- | --- | --- |
| Training | 6,000 | 30,000 | Build vocabulary and update Model 1 |
| Validation | 1,000 | 5,000 | Select the best training epoch |
| Test | 1,000 | 5,000 | Compare both models on held-out items |

## What CLIP does

CLIP stands for Contrastive Language–Image Pretraining. It learned from paired images and descriptions to give matching pairs higher scores than unrelated pairs. Here the pretrained weights stay fixed. The system can rank Flickr8k captions without fitting CLIP to this dataset.

The ViT-B/32 image encoder divides a 224 × 224 input into 49 patches of 32 × 32 pixels. Attention lets each patch use information from other parts of the picture. The text Transformer uses surrounding language context to represent a caption. The processor limits each input to 77 tokens, including special tokens.

extract.py processes up to 32 images and their 160 captions at once. Separate projections produce a 512-value vector for each item. L2 normalization divides a vector by its length. This makes a dot product equal to cosine similarity for these unit vectors.

## Files written under each features split

| File | Contents and lookup |
| --- | --- |
| image.npy | N × 512 float32 values. Row i represents one image. |
| text.npy | N × 5 × 512 float32 values. Entry [i, j] represents caption j of image i. |
| index.jsonl | One record per image with split ID, filename, Parquet file and row, and five original captions. |

verify.py checks shapes, row numbering, caption counts, data types and unit lengths. It also checks that the average paired similarity exceeds the average after shifting image rows by one. This catches many alignment errors but cannot certify every pairing.

# How ResNet and LSTM encode a pair

## ResNet 50 extracts visual features

A residual network learns changes to a representation. A shortcut carries earlier information around a group of convolutional layers and adds it to the learned changes. These shortcuts help deep networks preserve information and propagate gradients. ResNet-50 is a 50-layer architecture.

prepare_resnet.py loads torchvision’s ImageNet V2 weights and applies their standard image transform. It replaces the classification layer with an identity operation. The pooled output describes the photograph with 2,048 values instead of assigning an ImageNet class.

The backbone stays frozen, so training can reuse its outputs each epoch. For example, model1/train_resnet50.pt stores the training features and filenames. During training, encode_image applies layer normalization, learns a 2,048-to-256 linear projection and converts the result to a unit vector.

## LSTM encodes the words in order

Long Short-Term Memory is a recurrent neural network. At each word, a forget gate controls which previous information remains, an input gate controls what enters memory, and an output gate controls what the hidden state exposes. This lets a later word such as “snow” change how the model represents a scene involving dogs.

| Stage in train_model1.py | What happens to a caption |
| --- | --- |
| tokens and vocabulary | Lowercase and keep up to 32 tokens. Include words seen at least twice in training. The reference vocabulary has 4,446 entries including padding and unknown tokens. |
| data | Convert each token to an ID. Use 1 for unknown words and 0 for padding. Verify the cached filenames match the index order. |
| Embedding and LSTM | Learn 192 values per token. A single forward LSTM produces a 256-value hidden state at each position. |
| encode_text | Average the states of real words, excluding padding. Apply layer normalization, a learned projection and L2 normalization. |

For example, the caption “Two brown dogs wrestle in the snow” yields seven token IDs followed by 25 padding positions. The LSTM produces 32 states, but only the first seven contribute to the average.

The result is one 256-value vector for the whole sentence. The LSTM reads an existing caption. A caption generator would also need a way to predict and emit successive words.

# How Model 1 learns to match pairs

## Building a training batch

train_model1.py shuffles 6,000 image indices each epoch. A full batch contains 128 distinct images and one caption per image. Each image starts at a random caption and advances by one each epoch. Over ten epochs, each of its five captions appears twice.

The rotation keeps two correct captions for the same photograph from competing as negatives within one batch. Captions from different images can still describe similar scenes. The loss treats those pairs as negatives because their image IDs differ.

## Why the loss works in both directions

For a batch of B pairs, the model multiplies the B × 256 image matrix by the transposed text matrix. The resulting B × B matrix contains one score per possible pair. The example below uses illustrative cosine scores before scaling.

| Query image | Caption A | Caption B | Caption C |
| --- | --- | --- | --- |
| A | 0.62 | 0.71 | 0.10 |
| B | 0.15 | 0.82 | 0.27 |
| C | 0.18 | 0.20 | 0.91 |

Image A ranks caption B first, so its row makes an error. Caption A ranks image A first, so its column succeeds. The correct pairs lie on the diagonal. Row and column rankings can disagree, which explains why the loss uses both directions.

The model divides similarities by a learned temperature, initially 0.07. A smaller temperature makes score differences more pronounced. clip_loss averages row-wise and column-wise cross-entropy. Each term rewards assigning more probability to the matching pair.

## Updates and checkpoint selection

AdamW uses a learning rate of 0.001. Training clips the gradient norm at 1 and bounds the similarity multiplier between 1 and 100. It updates the word embeddings, LSTM, normalization and projection layers, and temperature. The frozen ResNet never receives gradients.

After each epoch, the training loop sums the four validation recalls for image-to-text and text-to-image at ranks 1 and 5. The highest sum wins. Epoch 10 won with 127.04 combined points. The checkpoint stores the model state, vocabulary, epoch, loss and validation results. It contains no optimizer state for resuming training.

# How to read the retrieval results

## One real query from the test set

The first test image, 3385593926_d3e9c21170.jpg, shows dogs in snow. The table shows the top three captions computed from its saved CLIP vector and all 5,000 test caption vectors. Scores are rounded cosine similarities, not probabilities.

| Rank | Retrieved caption | Score | Same image |
| --- | --- | --- | --- |
| 1 | Two Dobermans fighting or playing together on a lawn. | 0.3663 | No |
| 2 | Two brown dogs playfully fight in the snow. | 0.3417 | Yes |
| 3 | Two brown dogs wrestle in the snow. | 0.3410 | Yes |

This query misses at rank 1 and succeeds within the first five results. The second correct caption earns no extra credit. Recall@K here means the percentage of queries with at least one valid match in their first K results.

## Test results

| Retrieval direction | CLIP R@1 | CLIP R@5 | Model 1 R@1 | Model 1 R@5 |
| --- | --- | --- | --- | --- |
| Image to text | 70.90% | 91.90% | 22.30% | 49.40% |
| Text to image | 53.66% | 80.72% | 16.44% | 40.82% |
| Text to text | 57.62% | 78.52% | 42.52% | 67.10% |

CLIP placed a correct caption first for 709 of 1,000 images. Model 1 did so for 223. Both used test queries against the test gallery. The difference reflects the entire training setup, including prior training data and architecture. It cannot isolate the effect of replacing one encoder.

## How ranking and labels work

retrieval.py flattens the five captions per image and repeats each image ID five times. Image-to-text scores form a 1,000 × 5,000 matrix. Transposing it gives the reverse search. Model 1 uses PyTorch topk for these directions and reuses retrieval.recall for text-to-text.

Text-to-text search excludes the query itself. A similar caption from a different photograph counts as a miss. For image-to-image search, removing the query leaves no labeled positives. The CLIP report therefore records null rather than zero.

# Running and checking the repository

Run commands from the repository root. The reference run used Python 3.15 on Apple Silicon. Create and activate a virtual environment using the README instructions. Install dependencies with python -m pip install -r requirements.txt. The first run needs internet access for model weights and data.

## First run in order

| Command | Expected outcome |
| --- | --- |
| python download.py | Four dataset shards and local CLIP files. Rerun after an interrupted download. |
| python extract.py | Three split directories with embeddings and index files. Model 1 also needs these indices. |
| python verify.py | Three successful checks. Each matched average exceeds the shifted average. |
| python retrieval.py | CLIP percentages in features/test/recall_percent.json. |
| python prepare_resnet.py | Three feature caches. Torchvision retrieves the ResNet weights on first use if absent. |
| python train_model1.py --epochs 10 | Saves model1/history.json and model1/best.pt, reloads the best epoch and writes model1/test.json. |

## Repeat evaluation without training

Run python retrieval.py for CLIP. For Model 1, run python train_model1.py --test-only with best.pt, test_resnet50.pt and the test index present. A fresh clone includes reference JSON results but excludes the local datasets, embeddings and checkpoint. Running training again replaces the previous checkpoint and history.

If the image path assertion fails, check that the indices and caches came from the same dataset revision and row order. After changing the ResNet weights or transforms, move the old caches aside and regenerate them. The cache check only compares paths.

## Figures and reproducibility

render_results.py reads both test reports and writes flickr8k_retrieval.png. render_flow.py produces flickr8k_flow.png. The repository includes the earlier diagram as flickr8k_flow_week1.png. Both rendering scripts use macOS fonts and are optional.

CLIP extraction uses half precision on Apple MPS and float32 on CPU. Model 1 chooses CUDA, MPS or CPU. Training sets the PyTorch seed to 42. Small changes in numerical precision or hardware can change rankings, especially for nearly tied candidates.
