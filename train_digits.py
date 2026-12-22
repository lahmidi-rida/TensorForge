"""Rebuild the digit experiment using the official MNIST test partition."""
import argparse
from pathlib import Path
import subprocess
import hashlib
import urllib.request
import json
import numpy as np

URL='https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
DIGEST='731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1'
EXE=Path('digits.exe').resolve()
WEIGHTS='cnn.weights'

def reduce_image(x):
    # Resample by exact pixel overlap. Quantization is shared with the canvas.
    weights=np.maximum(0,np.minimum(np.arange(28)+1,np.arange(1,9)[:,None]*3.5)
                       -np.maximum(np.arange(28),np.arange(8)[:,None]*3.5))/3.5
    return np.floor((weights@x@weights.T)*16/255+.5).reshape(-1,64)/16

def dataset(path):
    if not path.exists():
        urllib.request.urlretrieve(URL,path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Unexpected MNIST archive')
    with np.load(path,allow_pickle=False) as f:
        train=reduce_image(f['x_train'])
        return (train[:55000],f['y_train'][:55000]),(train[55000:],f['y_train'][55000:]),(reduce_image(f['x_test']),f['y_test'])

def encode(pair):
    x,y=pair
    return (str(len(y))+'\n'+''.join(str(int(label))+' '+' '.join(map(str,row))+'\n'
            for label,row in zip(y,x))).encode()

def metrics(y,p):
    cm=np.zeros((10,10),int)
    np.add.at(cm,(y,p),1)
    prec=cm.diagonal()/np.maximum(1,cm.sum(0))
    rec=cm.diagonal()/np.maximum(1,cm.sum(1))
    f1=2*prec*rec/np.maximum(1e-12,prec+rec)
    return dict(correct=int(cm.trace()),accuracy=float(cm.trace()/len(y)),precision=float(prec.mean()),
                recall=float(rec.mean()),f1=float(f1.mean()),matrix=cm.tolist())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path,nargs='?',default=Path('mnist.npz'))
    args=parser.parse_args()
    train,val,test=dataset(args.archive)
    # A new checkpoint invalidates the previous framework comparison.
    Path('comparison.json').unlink(missing_ok=True)
    subprocess.run(['g++','-O3','-std=c++17','-Wall','digits.cpp','-o',str(EXE)],check=True)
    with open('epochs.tsv','wb') as log:
        subprocess.run([EXE,'train',WEIGHTS,'10'],input=encode(train)+encode(val),stdout=log,check=True)
    history=np.loadtxt('epochs.tsv')
    logits=np.fromstring(subprocess.check_output([EXE,'predict',WEIGHTS],input=encode(test)),sep=' ').reshape(-1,10)
    assert logits.shape==(10000,10) and np.isfinite(logits).all()
    x,y=test
    p=logits.argmax(1)
    report=metrics(y,p)
    samples=[]
    for label in range(10):
        for other in range(10):
            indices=np.flatnonzero((y==label)&(p==other))
            if len(indices):
                i=int(indices[0])
                samples.append(dict(index=i,y=label,p=other,pixels=(x[i]*16).astype(int).tolist(),logits=logits[i].tolist()))
    report.update(epoch=int(history[:,2].argmin()+1),history=history.tolist(),examples=samples)
    Path('evaluation.json').write_text(json.dumps(report,indent=2))
    print(report['accuracy'],report['f1'],report['epoch'])

if __name__=='__main__':
    main()
