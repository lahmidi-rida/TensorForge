"""Independent CPU training and fixed-weight prediction parity with PyTorch."""
import sys
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from train_digits import dataset,metrics,encode,EXE,WEIGHTS,subprocess

torch.set_num_threads(4)
torch.manual_seed(42)
train,val,test=dataset(Path(sys.argv[1] if len(sys.argv)>1 else 'mnist.npz'))

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv2d(1,16,3)
        self.pool=nn.MaxPool2d(2)
        self.hidden=nn.Linear(144,48)
        self.head=nn.Linear(48,10)

    def forward(self,x):
        x=self.pool(self.conv(x.reshape(-1,1,8,8)).relu())
        return self.head(self.hidden(x.permute(0,2,3,1).reshape(-1,144)).relu())

model=Network()
opt=torch.optim.Adam(model.parameters(),lr=.003)
loss=nn.CrossEntropyLoss()
x,y=torch.tensor(train[0]).float(),torch.tensor(train[1]).long()
vx,vy=torch.tensor(val[0]).float(),torch.tensor(val[1]).long()
history=[]
best=float('inf')
for epoch in range(10):
    total=0.
    for idx in torch.randperm(len(y)).split(64):
        opt.zero_grad()
        cost=loss(model(x[idx]),y[idx])
        cost.backward()
        opt.step()
        total+=cost.item()*len(idx)
    with torch.no_grad():
        score=loss(model(vx),vy).item()
    history.append([epoch+1,total/len(y),score])
    print(epoch+1,score,flush=True)
    if score<best:
        best=score
        params={k:v.detach().clone() for k,v in model.state_dict().items()}
model.load_state_dict(params)
with torch.no_grad():
    tx=torch.tensor(test[0])
    report=metrics(test[1],model(tx.float()).argmax(1).numpy())
    report.update(history=history,epoch=int(np.argmin(np.array(history)[:,2])+1),torch_version=str(torch.__version__))
    # The C++ layers store input-major matrices and flattened channels last.
    model.double()
    weights=[np.fromstring(line,sep=' ') for line in Path(WEIGHTS).read_text().splitlines()]
    for i,layer in enumerate([model.conv,model.hidden,model.head]):
        w=weights[2*i].reshape(-1,len(layer.bias)).T.copy()
        layer.weight.copy_(torch.tensor(w).reshape_as(layer.weight))
        layer.bias.copy_(torch.tensor(weights[2*i+1]))
    cpp=np.fromstring(subprocess.check_output([EXE,'predict',WEIGHTS],input=encode(test)),sep=' ').reshape(-1,10)
    error=float(np.max(abs(model(tx).numpy()-cpp)))
    assert error<1e-8,error
    report['max_logit_error']=error
    Path('comparison.json').write_text(json.dumps(report,indent=2))
    print('accuracy',report['accuracy'],'maximum absolute error',error)
