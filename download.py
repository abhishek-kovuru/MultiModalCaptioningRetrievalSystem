from huggingface_hub import snapshot_download
snapshot_download("jxie/flickr8k",repo_type="dataset",revision="56f58c967835f7c508d684f36bd7897cca9d7634",local_dir="flickr8k",allow_patterns=["*.parquet","README.md"])
snapshot_download("openai/clip-vit-base-patch32",revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",local_dir="clip",allow_patterns=["*.json","merges.txt","pytorch_model.bin"])
