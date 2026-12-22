"""Bundle local assets without network imports or runtime dependencies."""
import json
from pathlib import Path

def load(name):
    return json.loads(Path(name).read_text(encoding='utf8'))

def build():
    weights=[list(map(float,line.split())) for line in Path('cnn.weights').read_text().splitlines()]
    assert list(map(len,weights))==[144,16,6912,48,480,10]
    data=load('evaluation.json')
    assert sum(map(sum,data['matrix']))==10000
    comparison=load('comparison.json') if Path('comparison.json').exists() else None
    template=Path('lab.template.html').read_text(encoding='utf8')
    payload=json.dumps([weights,data,comparison],separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    page=template.replace('/*PREDICT*/',Path('inference.js').read_text()).replace('/*DATA*/',payload)
    Path('DigitLab.html').write_text(page,encoding='utf8')

if __name__=='__main__':
    build()
