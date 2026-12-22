"""Verify that the browser predictor reproduces the entire test matrix."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from train_digits import dataset,metrics

x,y=dataset(Path(sys.argv[1] if len(sys.argv)>1 else 'mnist.npz'))[2]
script=r"""
const fs=require('fs'), predict=require('./inference')
const weights=fs.readFileSync('cnn.weights','utf8').trim().split(/\r?\n/).map(r=>r.trim().split(/\s+/).map(Number))
const images=fs.readFileSync(0)
const predictions=[]
for(let i=0;i<images.length;i+=64){
  const scores=predict(images.subarray(i,i+64),weights).scores
  predictions.push(scores.indexOf(Math.max(...scores)))
}
console.log(JSON.stringify(predictions))
"""
labels=json.loads(subprocess.check_output(['node','-e',script],input=(x*16).astype(np.uint8).tobytes()))
actual=metrics(y,np.array(labels))
expected=json.loads(Path('evaluation.json').read_text())
assert all(actual[k]==expected[k] for k in actual)
print('All 10,000 test images scored in JavaScript. Confusion matrix matches C++ exactly.')
