"""Compare initialization, inference, optimizer updates and resume against a reference checkout.

Requires the Linux CUDA environment and prepared extensions in both checkouts.
Scheduled full-dataset evaluations are excluded from the bounded training probe.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--dataset',choices=['50salads','gtea','breakfast'],required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--device',default='0')
    parser.add_argument('--seed',type=int,default=43)
    parser.add_argument('--split',type=int)
    args=parser.parse_args()
    results=[]
    with tempfile.TemporaryDirectory(prefix='dpm-diff-equivalence-') as directory:
        for name,root in [('reference',args.reference),('candidate',args.candidate)]:
            command=[sys.executable,__file__,'--worker',str(root.resolve()),args.dataset,
                     str(Path(directory)/name),'--data-root',str(args.data_root.resolve()),
                     '--device',args.device,'--seed',str(args.seed),'--split',str(args.split or (3 if args.dataset == 'breakfast' else 2)),'--weights-root',str(args.candidate.resolve()/'trained_models')]
            result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            if result.returncode:
                raise RuntimeError(name+' probe failed:\n'+result.stdout[-6000:])
            row=next(x for x in result.stdout.splitlines() if x.startswith('EQUIVALENCE_RESULT '))
            results.append(json.loads(row.split(' ',1)[1]))
    differences=[key for key in results[0] if results[0][key]!=results[1][key]]
    if differences:raise AssertionError('Different results: '+', '.join(differences))
    print('Exact match:',args.dataset,'initialization seeds 41–45, inference, gradients, Adam and resume')


def worker():
    import argparse
    import hashlib
    import json
    import os
    import random
    import sys
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('dataset')
    p.add_argument('output', type=Path)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--device',default='0')
    p.add_argument('--weights-root',type=Path,required=True)
    p.add_argument('--seed',type=int,default=43)
    p.add_argument('--split',type=int,default=2)
    a = p.parse_args()
    r = a.root.resolve()
    d = a.dataset
    engine = (r / 'dpm_diff/profiles' / d) if (r/'dpm_diff/profiles'/d).exists() else r/'engines'/d
    if (r/'dpm_diff/trainer.py').exists():
        engine=r/'dpm_diff'
    os.environ.update(DPM_DIFF_DATASET=d, CUDA_VISIBLE_DEVICES=a.device, PYTHONHASHSEED='42', EXPERIMENT_SEED='42',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8', PATCH_MANUAL_LAUNCH='1',
                      LDF_REPLACEMENT_MANUAL_LAUNCH='1', MAMBA_DECODER_VARIANT='M1',
                      REPRO_REGULAR_GATHER='1', REPRO_SCAN_IMPLEMENTATION='private_store',
                      REPRO_BACKEND='deterministic', OMP_NUM_THREADS='1')
    sys.path[:0] = [str(x) for x in [engine, r/'dpm_diff', engine/'third_party/mamba',
                       engine/'third_party/causal-conv1d', r/'third_party/mamba',
                       r/'third_party/causal-conv1d', r/'engines/common']]
    import numpy as np
    import torch
    if (engine/"trainer.py").exists():
        from trainer import Trainer, formal_policy, set_random_seed
    else:
        from main import Trainer, formal_policy, set_random_seed
    from dataset import get_data_dict, VideoFeatureDataset
    if (engine/'ops.py').exists():
        from ops import patches, overlap_add, p4
        from model import pool_condition, patch_targets
    else:
        from patch_ops import patches, overlap_add
        from p0_vote import p4
    if (engine/"network.py").exists():
        from network import pool_condition, patch_targets
    elif not (engine/'ops.py').exists():
        from patch_label_model import pool_condition, patch_targets

    torch.set_num_threads(2)
    formal_policy()
    data = a.data_root / d
    events = np.loadtxt(data/'mapping.txt', dtype=str)[:,1].tolist()
    split = a.split
    seed = a.seed
    c = json.loads((r/f'configs/seed{seed}/{d}/S{split}.json').read_text())

    def digest(value):
        h = hashlib.sha256()
        def visit(x):
            if torch.is_tensor(x):
                x=x.detach().cpu().contiguous();h.update(str((x.dtype,tuple(x.shape))).encode());h.update(x.numpy().tobytes())
            elif isinstance(x,np.ndarray):
                h.update(str((x.dtype,x.shape)).encode());h.update(x.tobytes())
            elif isinstance(x,dict):
                for k,v in x.items():visit(k);visit(v)
            elif isinstance(x,(tuple,list)):
                h.update(type(x).__name__.encode())
                for v in x:visit(v)
            else:h.update(repr(x).encode())
        visit(value)
        return h.hexdigest()

    def rng():return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())
    def trainer(seed):
        import copy
        from utils import load_config_file
        selected=load_config_file(r/f'configs/seed{seed}/{d}/S{split}.json')
        set_random_seed(seed)
        return Trainer(copy.deepcopy(selected['encoder_params']),copy.deepcopy(selected['decoder_params']),
                       copy.deepcopy(selected['diffusion_params']),events,selected['sample_rate'],
                       selected['temporal_aug'],selected['set_sampling_seed'],selected['postprocess'],torch.device('cuda'))

    results={'initialization':[]}
    for initial_seed in range(41,46):
        t=trainer(initial_seed)
        results['initialization'].append(dict(seed=initial_seed,state=digest(t.model.state_dict()),
            parameters=list(t.model.named_parameters()) and [n for n,v in t.model.named_parameters()],
            buffers=[n for n,v in t.model.named_buffers()],rng=digest(rng())))
        del t

    t=trainer(seed)
    weight=a.weights_root/f'seed{seed}/{d}/S{split}.model'
    record=next(x for x in json.loads((r/'trained_models/index.json').read_text())['models'] if (x['dataset'],x['seed'],x['split'])==(d,seed,split))
    assert hashlib.sha256(weight.read_bytes()).hexdigest()==record['sha256']
    t.model.load_state_dict(torch.load(weight,map_location='cpu'),strict=True)
    t.model.cuda().eval()
    videos=[Path(x).stem for x in (data/f'splits/test.split{split}.bundle').read_text().split()]
    ds=VideoFeatureDataset(get_data_dict(str(data/'features'),str(data/'groundTruth'),videos[:1],events,
        c['sample_rate'],c['temporal_aug'],c['boundary_smooth']),len(events),'test')
    hooks=[];intermediate=[]
    def capture(name):
        def hook(m,args,out):intermediate.append((name,digest(out)))
        return hook
    hooks.append(t.model.encoder.register_forward_hook(capture('encoder')))
    hooks.append(t.model.decoder.register_forward_pre_hook(lambda m,args: intermediate.append(('decoder_inputs',digest(args)))))
    hooks.append(t.model.decoder.register_forward_hook(capture('decoder')))
    before=digest(rng())
    with torch.no_grad():video,pred,gt=t.test_single_video(0,ds,'decoder-agg',torch.device('cuda'))
    results['inference']=dict(video=video,prediction=digest(np.asarray(pred)),length=len(pred),intermediate=intermediate,rng_before=before,rng_after=digest(rng()))
    for h in hooks:h.remove()
    del t

    results['edges']=[]
    for length in [1,3,4,5,9,10,17]:
        x=torch.arange(length*64,dtype=torch.float32).reshape(1,length,64)
        pp=patches(x);z=pp.reshape(1,-1,8,64)
        pooled=pool_condition(x.transpose(1,2))
        results['edges'].append((length,digest(pp),digest(overlap_add(z,length)),digest(pooled)))
    results['votes']=[p4(np.array(x))[0].tolist() for x in [[1,1,2,2],[2,1,1,2],[1,2,3,4],[1,2,2]]]
    for length in [1,3,5,9]:
        y=torch.zeros(1,len(events),length,dtype=torch.long);y[:,0]=1
        results['edges'].append(('constant_targets',length,digest(patch_targets(y))))

    train_videos=[Path(x).stem for x in (data/f'splits/train.split{split}.bundle').read_text().split()]
    raw=VideoFeatureDataset(get_data_dict(str(data/'features'),str(data/'groundTruth'),train_videos,events,
        c['sample_rate'],c['temporal_aug'],c['boundary_smooth']),len(events),'train')
    class ShortDataset:
        def __len__(self):return 8 if d=='50salads' else 5
        def __getitem__(self,i):return raw[i]
        def get_class_weights(self):return raw.get_class_weights()
    short=ShortDataset()

    def train(folder,epochs):
        t=trainer(seed)
        # Inference is checked independently; exclude scheduled full-dataset evaluation
        # from this bounded optimizer/resume comparison, identically on both versions.
        t.test=lambda *args,**kwargs: dict(Acc=0.,Edit=0.,**{'F1@10':0.,'F1@25':0.,'F1@50':0.})
        t.last_encoder_metrics=dict(Acc=0.,Edit=0.,**{'F1@10':0.,'F1@25':0.,'F1@50':0.})
        updates=[]
        original=torch.optim.Adam.step
        def step(opt,*args,**kwargs):
            gradients=digest({n:p.grad for n,p in t.model.named_parameters() if p.grad is not None})
            result=original(opt,*args,**kwargs)
            updates.append((gradients,digest(t.model.state_dict()),digest(opt.state_dict()),digest(rng())))
            return result
        torch.optim.Adam.step=step
        try:
            t.train(short,short,short,c['loss_weights'],c['class_weighting'],c['soft_label'],
                epochs,c['batch_size'],c['learning_rate'],c['weight_decay'],str(data/'groundTruth'),
                str(folder),c['log_freq'],False,random_seed=seed)
        finally:torch.optim.Adam.step=original
        state=torch.load(folder/'latest.pt',map_location='cpu')
        keys=['model','optimizer','epoch','step','rng_state','gradient_accumulation']
        return dict(updates=updates,state=digest({k:state[k] for k in keys}),rng=digest(rng()))

    a.output.mkdir(parents=True,exist_ok=True)
    continuous=train(a.output/'continuous',2)
    part1=train(a.output/'resumed',1)
    part2=train(a.output/'resumed',2)
    assert continuous['updates']==part1['updates']+part2['updates']
    assert continuous['state']==part2['state']
    assert continuous['rng']==part2['rng']
    results['training']=continuous
    print('EQUIVALENCE_RESULT '+json.dumps(results),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        sys.argv.pop(1)
        worker()
    else:
        main()
