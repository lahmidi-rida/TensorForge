"""Compare time pooling with ordered features on unseen groups."""
import json
from pathlib import Path
import subprocess
import tempfile
import sys
import numpy as np


def synthetic():
    rng = np.random.default_rng(1701)
    for group in range(5):
        hand = rng.normal(.4,.02,(1,21,3))
        for _ in range(6):
            for axis in (0,1):
                seq = np.zeros((30,2,21,3))
                seq[:,0] = hand+rng.normal(0,.012,(30,21,3))
                seq[:,0,:,axis] += np.linspace(-.1,.1,30)[:,None]
                yield str(group), 'forward'+str(axis), seq.reshape(30,126)
                yield str(group), 'reverse'+str(axis), seq[::-1].reshape(30,126)


def load(folder):
    for path in sorted(Path(folder).glob('*/*/*.npy')):
        yield path.parent.parent.name,path.parent.name,np.load(path,allow_pickle=False)


def features(x, mode):
    if x.shape!=(30,126) or not np.isfinite(x).all():
        raise ValueError('Expected finite (30,126) landmarks')
    hands = x.astype(float).reshape(30,2,21,3)
    wrist = hands[:,:,:1]
    pose = hands-wrist
    # Retain global motion, center each hand relative to its mean position.
    pose[:,:,0] = (wrist-wrist.mean(axis=0))[:,:,0]
    pooled = pose.reshape(1 if mode=='pooled' else 5,-1,126).mean(axis=1)
    if mode=='motion':
        # Isolate the two wrist trajectories from finger shape variation.
        pooled = pooled.reshape(5,2,21,3)[:,:,0]
    return pooled.ravel().round(7)


def evaluate(records, exe):
    if not records:
        raise ValueError('Expected GROUP/LABEL/*.npy')
    groups,labels,seq = zip(*records)
    classes = sorted(set(labels))
    y = np.array([classes.index(l) for l in labels])
    if len(classes)<2 or len(set(groups))<2:
        raise ValueError('Need multiple groups and classes')
    result = dict(classes=classes, examples=len(y), groups=len(set(groups)))
    for mode in ('pooled','ordered','motion'):
        x = np.stack([features(s,mode) for s in seq])
        confusion = np.zeros((len(classes),len(classes)),dtype=int)
        scores = {}
        for g in sorted(set(groups)):
            test = np.array(groups)==g
            train = ~test
            if set(y[train])!=set(y):
                raise ValueError('Each label must occur in at least two groups')
            z = (x-x[train].mean(0))/np.maximum(.01,x[train].std(0))
            header = [train.sum(),test.sum(),x.shape[1],len(classes)]
            data = ' '.join(map(str,header))+'\n'+' '.join(map(str,y[train]))+'\n'
            data += ' '.join(map(str,np.concatenate([z[train],z[test]]).ravel()))
            pred = np.array(list(map(int,subprocess.check_output([str(exe)],input=data,text=True).split())))
            assert pred.shape==y[test].shape and np.all((pred>=0)&(pred<len(classes)))
            np.add.at(confusion,(y[test],pred),1)
            scores[g]=float(np.mean(pred==y[test]))
        f1 = 2*confusion.diagonal()/(confusion.sum(0)+confusion.sum(1))
        result[mode]=dict(accuracy=float(confusion.trace()/len(y)),
            macro_f1=float(f1.mean()),by_group=scores,confusion=confusion.tolist())
    return result


if __name__=='__main__':
    demo = len(sys.argv)==1
    records = list(synthetic() if demo else load(sys.argv[1]))
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/'gesture.exe'
        subprocess.run(['g++','-std=c++17','-O2','gesture.cpp','-o',str(exe)],check=True)
        result = evaluate(records,exe)
    result['data']='synthetic motion pairs' if demo else 'user files'
    if demo:
        assert result['pooled']['accuracy']<=.5 and result['motion']['accuracy']>.8
        assert result['ordered']['accuracy']>result['pooled']['accuracy']
    print(json.dumps(result,indent=2))
