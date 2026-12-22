"""Render a README figure from recorded predictions without plotting dependencies."""
from pathlib import Path
import json
data=json.loads(Path('evaluation.json').read_text())
cm=data['matrix']
examples=sorted((s for s in data['examples'] if s['p']!=s['y']),
                key=lambda s:-cm[s['y']][s['p']])[:3]
parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 418" role="img" aria-label="MNIST confusion matrix and three most common errors">',
       '<rect width="960" height="418" rx="16" fill="#151c25"/>']
def text(x,y,s,size=14,color='#f5f4ef',anchor='start'):
    parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" font-size="{size}" text-anchor="{anchor}">{s}</text>')
def rect(x,y,w,h,color,a=1,r=2):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" opacity="{a:.4f}" rx="{r}"/>')

lime='#d0fe75'
grey='#acbbc9'
text(30,37,'TensorForge   /   MNIST',21)
text(30,64,'Rows show true digits. Columns show predictions.',14,grey)
for i,row in enumerate(cm):
    text(36,120+i*29,i,14,grey,'middle')
    text(72+i*38,93,i,14,grey,'middle')
    for j,n in enumerate(row):
        x,y=55+j*38,102+i*29
        rect(x,y,35,26,lime if i==j else '#ff9167',.96 if i==j else .06+.85*n/30)
        text(x+17,y+17,n or '·',12,'#12211c' if i==j or n>=18 else '#eef1ef','middle')
text(490,51,f"{data['accuracy']:.2%}",40,lime)
text(667,47,f"{data['correct']:,} correct out of 10,000",17)
text(490,90,'Most frequent mistakes',20)
for i,s in enumerate(examples):
    y=106+i*98
    rect(490,y,84,84,'#253342')
    for j,v in enumerate(s['pixels']):
        rect(493+(j%8)*10,y+3+(j//8)*10,9,9,lime,v/16,1)
    a,b=s['y'],s['p']
    text(597,y+32,f'Written {a}   →   predicted {b}',20)
    text(597,y+59,f'{cm[a][b]} cases   /   example #{s["index"]}',15,grey)
parts.append('</svg>')
Path('mnist.svg').write_text('\n'.join(parts),encoding='utf8')
