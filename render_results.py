"""Render all six Flickr8k recall metrics from the four test reports."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
TASKS = [('Image to text','image_to_text','i2t'), ('Text to image','text_to_image','t2i'),
         ('Text to text','text_to_text','t2t')]
MODELS = [
    ('CLIP ViT-B/32', 'Pretrained', 'features/test/recall_percent.json'),
    ('ResNet-50 + LSTM', 'Mean pooling', 'resnet50_lstm/test.json'),
    ('ResNet-50 + LSTM', 'Attention pooling', 'resnet50_lstm_attention/test.json'),
    ('ViT-B/16 + GPT-2 Small', 'Frozen encoders', 'vit_gpt2/test.json'),
]


def reports():
    for name, detail, path in MODELS:
        data = json.loads((ROOT/path).read_text())
        values = [data['test_percent'][f'{short}_R@{k}'] if 'test_percent' in data
                  else data[key][f'R@{k}'] for _,key,short in TASKS for k in (1,5)]
        yield name, detail, values


def render():
    image = Image.new('RGB', (3000, 1490), 'white')
    draw = ImageDraw.Draw(image)
    ink, muted, blue, teal = '#112D48', '#476077', '#265DAB', '#00776D'

    def label(x, y, text, size, color=ink, bold=False, left=False):
        for family in ('Arial', 'DejaVuSans'):
            fontname = ('Arial Bold' if bold else 'Arial') if family == 'Arial' else family + ('-Bold' if bold else '')
            try:
                font = ImageFont.truetype(fontname+'.ttf', size)
                break
            except OSError:
                if family == 'DejaVuSans':
                    raise
        draw.text((x,y),text,font=font,fill=color,anchor='lm' if left else 'mm')

    label(90,108,'Flickr8k retrieval performance',78,bold=True,left=True)
    label(92,205,'Held-out test set   /   1,000 images   /   5,000 captions',42,muted,left=True)
    label(2540,200,'Higher recall is better',41,teal,True)
    label(92,389,'Model and pooling',43,ink,True,True)
    for j,(task,_,_) in enumerate(TASKS):
        x = 755+j*720
        draw.rounded_rectangle((x,300,x+700,412),18,ink)
        label(x+350,356,task,47,'white',True)
        for i,k in enumerate([1,5]):
            label(x+175+i*350,471,f'Recall@{k}',40,[blue,teal][i],True)
    for i,(name,detail,values) in enumerate(reports()):
        y = 526+i*192
        if i%2 == 0:
            draw.rectangle((66,y,2934,y+192),'#F1F5F9')
        label(94,y+64,name,51,ink,True,True)
        label(95,y+130,detail,41,muted,left=True)
        for j,value in enumerate(values):
            x = 930+(j//2)*720+(j%2)*350
            label(x,y+68,f'{value:.2f}%',52,ink,True)
            draw.rectangle((x-138,y+121,x+138,y+145),'#DAE3EC')
            draw.rectangle((x-138,y+121,x-138+round(value*2.76),y+145),[blue,teal][j%2])
    draw.line((66,1295,2934,1295),'#CAD6E0',3)
    label(92,1352,'Recall@K measures the share of queries with a correct match in the first K results. All bars span 0–100%.',39,muted,left=True)
    label(92,1418,'Text-to-text search excludes the query and accepts the four other captions for the same image.',39,muted,left=True)
    image.save(ROOT/'flickr8k_retrieval.png',dpi=(300,300))


if __name__ == '__main__':
    render()
