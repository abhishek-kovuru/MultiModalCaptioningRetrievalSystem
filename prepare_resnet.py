"""Cache frozen ResNet features in the same row order as the original Flickr8k indices."""
import io
import json
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
import torch
from torchvision.models import resnet50, ResNet50_Weights

@torch.no_grad()
def main():
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    weights = ResNet50_Weights.IMAGENET1K_V2
    net = resnet50(weights=weights)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    transform = weights.transforms()
    print('Frozen ResNet-50', device)
    Path('resnet50_lstm').mkdir(exist_ok=True)
    for split in ('validation', 'test', 'train'):
        dest = Path(f'resnet50_lstm/{split}_resnet50.pt')
        names = [json.loads(line)['path'] for line in Path(f'features/{split}/index.jsonl').read_text().splitlines()]
        if dest.exists() and torch.load(dest, weights_only=True)['paths'] == names:
            continue
        paths, vectors = [], []
        for file in sorted(Path('flickr8k/data').glob(split+'-*.parquet')):
            for batch in pq.ParquetFile(file).iter_batches(batch_size=32, columns=['image']):
                images = []
                for row in batch.to_pylist():
                    image = row['image']
                    paths.append(image['path'])
                    with Image.open(io.BytesIO(image['bytes'])) as im:
                        images.append(transform(im.convert('RGB')))
                vectors.append(net(torch.stack(images).to(device)).cpu())
                if len(vectors)%20 == 1:
                    print(split, len(paths))
        assert paths == names
        x = torch.cat(vectors)
        assert x.shape == (len(names),2048) and torch.isfinite(x).all()
        torch.save(dict(features=x, paths=paths),dest.with_suffix('.tmp'))
        dest.with_suffix('.tmp').replace(dest)
        print('Saved',split,x.shape)

if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
