from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json
clip=json.loads(Path('features/test/recall_percent.json').read_text())
model=json.loads(Path('model1/test.json').read_text())['test_percent']
im=Image.new('RGB',(2400,590),'white')
d=ImageDraw.Draw(im)
def font(bold,size):
 return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)
cols=[(a,b,k) for a,b in [('I2T','image_to_text'),('T2I','text_to_image'),('T2T','text_to_text')] for k in ['R@1','R@5']]
rows=[['Model']+[a+' '+k for a,b,k in cols],
 ['Pretrained CLIP ViT-B/32']+[f'{clip[b][k]:.2f}%' for a,b,k in cols],
 ['Model 1 — ResNet-50 + LSTM']+[f'{model[a.lower()+"_"+k]:.2f}%' for a,b,k in cols]]
for i,row in enumerate(rows):
 y=30+i*140
 d.rectangle((30,y,2370,y+140),['#163450','#ffffff','#edf5fa'][i])
 for j,t in enumerate(row):
  x=30 if j==0 else 750+(j-1)*270
  if j in [1,3,5]:d.line((x,y,x,y+140),fill='#456078' if not i else '#cddce6',width=2)
  d.text((x+(135 if j else 30),y+70),t,font=font(not i or not j,42),anchor='mm' if j else 'lm',fill='white' if not i else '#142f48')
d.rectangle((30,170,2370,450),outline='#cddce6',width=2)
for i,(abbr,name) in enumerate([('I2T','Image-to-Text Retrieval'),('T2I','Text-to-Image Retrieval'),('T2T','Text-to-Text Retrieval')]):
 x=60+800*i
 d.text((x,518),abbr,font=font(True,40),anchor='lm',fill='#163450')
 d.text((x+86,518),'— '+name,font=font(False,40),anchor='lm',fill='#304f66')
im.save('flickr8k_retrieval.png',dpi=(300,300))
