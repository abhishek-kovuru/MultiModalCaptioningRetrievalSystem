from PIL import Image,ImageDraw,ImageFont
im=Image.new('RGB',(2800,3200),'white')
d=ImageDraw.Draw(im)
N='#15324b';B='#21589f';G='#006e62';S='#51697e';W='white'
def box(x,y,w,h,c):
 d.rounded_rectangle(((x-w/2)*2,2*y,(x+w/2)*2,2*(y+h)),24,c)
def t(x,y,a,n=22,c=N,b=0):
 f=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',2*n)
 d.text((2*x,2*y),a,font=f,anchor='mm',fill=c)
def line(*p):
 d.line([(2*x,2*y) for x,y in p],fill=S,width=6)
def arrow(x,y,z):
 line((x,y),(x,z-8))
 d.polygon([(2*x,2*z),(2*x-16,2*z-24),(2*x+16,2*z-24)],fill=S)
t(700,52,'Flickr8k multimodal retrieval',46,N,1)
t(700,104,'Hugging Face   /   8,000 images   /   40,000 captions   /   5 captions per image',24,S)
for x,a,b in [(260,'Training','6,000 images · 30,000 captions'),(700,'Validation','1,000 images · 5,000 captions'),(1140,'Test','1,000 images · 5,000 captions')]:
 box(x,145,420,98,'#edf3f8')
 t(x,175,a,25,N,1)
 t(x,214,b,22,S)
for x in (260,700,1140):line((x,243),(x,270))
line((260,270),(1140,270))
for x,c,bg,title,sub,enc,steps in [
(365,B,'#eaf2ff','Pretrained CLIP ViT-B/32','Baseline · No Flickr8k training',[
('Image encoder','ViT-B/32','512-D projection'),('Text encoder','Transformer','512-D projection')],[
('Normalize image and text vectors','L2 normalization in a shared 512-D space'),
('Save embeddings for each split','NumPy arrays and a caption index'),
('Load test embeddings','1,000 image vectors and 5,000 caption vectors')]),
(1035,G,'#e3f5f0','Model 1 · ResNet-50 + LSTM','Train on the original Flickr8k images and captions',[
('Frozen ResNet-50','2,048-D features','256-D projection'),('Trainable LSTM','192-D word vectors','Mean pool · project to 256-D')],[
('Normalize and compare vectors','Cosine similarity with a learned temperature'),
('Train with symmetric CLIP loss','AdamW · 10 epochs · up to 128 pairs per batch'),
('Select by validation recall','Reload epoch 10 weights and encode the test split')])]:
 arrow(x,270,300)
 box(x,300,630,100,c)
 t(x,332,title,29,W,1)
 t(x,371,sub,22,W)
 for u,(a,b,e) in zip([x-162,x+162],enc):
  arrow(u,400,435)
  box(u,435,306,133,bg)
  t(u,466,a,24,c,1)
  t(u,503,b)
  t(u,541,e,20)
  line((u,568),(u,590),(x,590))
 arrow(x,590,617)
 for i,(a,b) in enumerate(steps):
  y=617+133*i
  box(x,y,630,98,bg)
  t(x,y+31,a,25,c,1)
  t(x,y+69,b)
  if i<2:arrow(x,y+98,y+133)
 line((x,981),(x,1005),(700,1005))
arrow(700,1005,1035)
box(700,1035,1300,135,N)
t(700,1067,'Test queries against the test gallery',30,W,1)
t(700,1109,'Rank by cosine similarity within each model. Measure Recall@1 and Recall@5.',23,W)
t(700,1144,'For text-to-text retrieval, exclude the query and count the other four captions of its image as matches.',21,W)
arrow(700,1170,1203)
for x,a,c in [(650,'Pretrained CLIP',B),(1110,'ResNet-50 + LSTM',G)]:
 t(x,1230,a,26,c,1)
 t(x-105,1270,'R@1',22,S,1)
 t(x+105,1270,'R@5',22,S,1)
t(214,1270,'Retrieval task',22,S,1)
import json
from pathlib import Path
clip=json.loads(Path('features/test/recall_percent.json').read_text())
m=json.loads(Path('model1/test.json').read_text())['test_percent']
for i,(k,p) in enumerate([('image_to_text','i2t'),('text_to_image','t2i'),('text_to_text','t2t'),('image_to_image','i2i')]):
 y=1323+i*54
 if i%2==0:box(700,y-27,1300,54,'#eef4f8')
 t(214,y,k.replace('_',' ').capitalize(),23,N,1)
 for j,r in enumerate(['R@1','R@5']):
  for x,v,c in [(545,(clip[k] or {}).get(r),B),(1005,m.get(p+'_'+r),G)]:
   t(x+j*210,y,'N/A' if v is None else f'{v:.2f}%',24,c,1)
t(700,1558,'Image-to-image recall is unavailable because Flickr8k has no similarity labels for distinct images.',22,S)
im.save('flickr8k_flow.png',dpi=(300,300))
im.resize((700,800)).save('/private/tmp/flow_preview.png')
