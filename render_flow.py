"""Render the four Flickr8k retrieval paths using the saved test reports."""
import json
from PIL import Image, ImageDraw, ImageFont
from render_results import ROOT, MODELS, TASKS, reports

INK, GRAY = '#112D48', '#486076'
COLORS = ['#21589F', '#006D60', '#604396', '#974818']
PALE = ['#EBF3FF', '#E2F5EF', '#F2EEFC', '#FFF1E5']
CENTERS = [230, 610, 990, 1370]
STAGES = [
    [('ViT-B/32', 'Image Transformer'), ('Text Transformer', 'Up to 77 tokens'),
     ('512-D embeddings', 'L2 normalization'), ('Pretrained weights', 'No Flickr8k training')],
    [('Frozen ResNet-50', '2,048-D image features'), ('Trainable LSTM', 'Mean of valid word states'),
     ('256-D embeddings', 'Learn both projections'), ('Symmetric CLIP loss', 'Train LSTM and projections')],
    [('Frozen ResNet-50', '2,048-D image features'), ('Trainable LSTM', 'Attention over word states'),
     ('256-D embeddings', 'Learn both projections'), ('Symmetric CLIP loss', 'Train attention and LSTM')],
    [('Frozen ViT-B/16', '768-D image CLS vector'), ('Frozen GPT-2 Small', 'Last valid token state'),
     ('256-D embeddings', 'Learn both projections'), ('Symmetric CLIP loss', 'Tune projections and scale')],
]


def render():
    image = Image.new('RGB', (3200, 3260), 'white')
    d = ImageDraw.Draw(image)

    def box(x,y,w,h,fill):
        d.rounded_rectangle((2*x-w,2*y,2*x+w,2*(y+h)),radius=22,fill=fill)

    def text(x,y,label,size=24,color=INK,bold=False,width=1500):
        font = ImageFont.truetype('Arial Bold.ttf' if bold else 'Arial.ttf',size*2)
        assert font.getlength(label) < width*2, label
        d.text((2*x,2*y),label,font=font,fill=color,anchor='mm')

    def line(x,y,u,v):
        d.line((2*x,2*y,2*u,2*v),fill=GRAY,width=5)

    def arrow(x,y,end):
        line(x,y,x,end-7)
        d.polygon([(2*x,2*end),(2*x-15,2*end-21),(2*x+15,2*end-21)],fill=GRAY)

    text(800,56,'Flickr8k multimodal retrieval',48,INK,True)
    text(800,110,'8,000 images   /   40,000 captions   /   5 captions per image',27,GRAY)
    for x,title,desc in [(300,'Training · 6,000 images','30,000 captions'),
                         (800,'Validation · 1,000 images','5,000 captions'),
                         (1300,'Test · 1,000 images','5,000 captions')]:
        box(x,152,480,96,'#EFF4F8')
        text(x,184,title,26,INK,True)
        text(x,220,desc,23,GRAY)
    text(800,290,'Each model encodes images and captions independently, then compares their normalized vectors.',25)
    line(230,330,1370,330)
    line(800,313,800,330)
    results = list(reports())
    for i,(name,detail,_) in enumerate(results):
        x,c,bg = CENTERS[i],COLORS[i],PALE[i]
        arrow(x,330,361)
        box(x,361,360,104,c)
        text(x,396,name,27,'white',True,345)
        text(x,435,detail,23,'white')
        # Both encoder inputs share a single block. Neither feeds the other.
        arrow(x,465,500)
        box(x,500,360,244,bg)
        for j,(title,description) in enumerate(STAGES[i][:2]):
            y = 500 + 122*j
            text(x,y+24,['IMAGE','TEXT'][j],17,c,True)
            text(x,y+58,title,25,INK,True,344)
            text(x,y+94,description,22,GRAY,False,344)
        line(x-151,622,x+151,622)
        for j,(title,description) in enumerate(STAGES[i][2:]):
            y=779+133*j
            arrow(x,y-35,y)
            box(x,y,360,98,bg)
            text(x,y+31,title,25,c,True,344)
            text(x,y+68,description,22,INK,False,344)
        report = ROOT / MODELS[i][2]
        epoch = json.loads(report.read_text()).get('best_epoch')
        caption = 'Fixed baseline'
        if epoch:
            history = json.loads(report.with_name('history.json').read_text())
            caption = f'Best epoch · {epoch} of {len(history)}'
        text(x,1045,caption,23,c,True)
        line(x,1070,x,1092)
    line(230,1092,1370,1092)
    arrow(800,1092,1120)
    box(800,1120,1500,112,INK)
    text(800,1156,'Test queries against the test gallery',31,'white',True)
    text(800,1200,'Select trained checkpoints by validation recall. Rank test results by cosine similarity.',25,'white')
    for j,(task,_,_) in enumerate(TASKS):
        x=620+365*j
        text(x,1275,task,26,INK,True)
        for k in range(2):
            text(x-83+k*166,1314,['R@1','R@5'][k],22,GRAY,True)
    text(240,1297,'Retrieval model',25,INK,True)
    for i,(name,detail,values) in enumerate(results):
        y=1344+i*54
        box(800,y,1500,50,PALE[i])
        label = ['CLIP ViT-B/32','ResNet-50 + LSTM · Mean','ResNet-50 + LSTM · Attention','ViT-B/16 + GPT-2 Small'][i]
        text(240,y+25,label,23,COLORS[i],True,377)
        for j,v in enumerate(values):
            text(537+365*(j//2)+166*(j%2),y+25,f'{v:.2f}%',24,INK,True)
    text(800,1592,'R@K counts queries with a correct match in the first K results. Text-to-text search excludes the query itself.',23,GRAY)
    image.save(ROOT/'flickr8k_flow_week1.png',dpi=(300,300))


if __name__ == '__main__':
    render()
