"""Download the two base encoders once for offline Flickr8k preparation."""
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import snapshot_download


def download(spec):
    name, repo, revision, files = spec
    snapshot_download(repo, revision=revision, local_dir=f"vit_gpt2/weights/{name}",
                      allow_patterns=["config.json", "model.safetensors", *files])
    print("Downloaded", repo)


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(download, [
            ("vit", "google/vit-base-patch16-224", "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3", ["preprocessor_config.json"]),
            ("gpt2", "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", ["tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"]),
        ]))
