import os,sys,json,hashlib,copy,random
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parents[2]/'third_party/mamba'),str(ROOT.parents[2]/'third_party/causal-conv1d')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));os.replace(tmp,path)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def digest(x):
    h=hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):
            a=v.detach().contiguous().cpu().numpy();h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
        elif isinstance(v,np.ndarray):h.update(str((v.shape,v.dtype)).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k,w in v.items():visit(k);visit(w)
        elif isinstance(v,(tuple,list)):
            h.update(type(v).__name__.encode())
            for w in v:visit(w)
        else:h.update(str((type(v).__name__,v)).encode())
    visit(x);return h.hexdigest()

def cfg(fold=1):return json.loads((ROOT/f'configs/S{fold}.json').read_text())

def configure(seed=42):
    from utils import set_random_seed
    from runtime import formal_policy
    set_random_seed(seed);formal_policy();torch.set_num_threads(2)

def construct(c=None):
    from trainer import Trainer
    c=c or cfg();data=Path(c['root_data_dir'])/'breakfast'
    events=[l.split()[1] for l in (data/'mapping.txt').read_text().splitlines()]
    return Trainer(copy.deepcopy(c['encoder_params']),copy.deepcopy(c['decoder_params']),copy.deepcopy(c['diffusion_params']),events,1,True,True,c['postprocess'],torch.device('cuda'))

def get_dataset(fold=1,kind='train',names=None):
    from dataset import get_data_dict,VideoFeatureDataset
    c=cfg(fold);data=Path(c['root_data_dir'])/'breakfast'
    events=[l.split()[1] for l in (data/'mapping.txt').read_text().splitlines()]
    names=names or [Path(v).stem for v in (data/f'splits/{kind}.split{fold}.bundle').read_text().split()]
    d=get_data_dict(str(data/'features'),str(data/'groundTruth'),names,events,1,True,3)
    return VideoFeatureDataset(d,48,kind),events,data

def class_weights(fold=1):
    c=cfg(fold);data=Path(c['root_data_dir'])/'breakfast';events=[l.split()[1] for l in (data/'mapping.txt').read_text().splitlines()];mapping={e:i for i,e in enumerate(events)}
    counts=np.zeros(48)
    for name in (data/f'splits/train.split{fold}.bundle').read_text().split():
        y=np.array([mapping[e] for e in (data/'groundTruth'/name).read_text().split()]);counts+=np.bincount(y,minlength=48)
    return torch.from_numpy(counts.sum()/((counts+10)*48)).float().cuda()

def criteria(fold=1):return nn.CrossEntropyLoss(ignore_index=-100,reduction='none'),nn.MSELoss(reduction='none'),nn.BCELoss(reduction='none')

def losses(m,data,cr):
    x,y,bd=data[:3];x=x.cuda();y=y.long().cuda();bd=bd.cuda()
    ce,mse,bce=cr
    terms=m.get_training_loss(x,F.one_hot(y,48).permute(0,2,1),bd,ce,mse,bce,ce,mse,bce,4)
    total=0
    for k,v in terms.items():total=total+cfg()['loss_weights'][k]*v
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite loss')
    return terms,total

def seed_worker(_):
    s=torch.initial_seed()%2**32;random.seed(s);np.random.seed(s)
