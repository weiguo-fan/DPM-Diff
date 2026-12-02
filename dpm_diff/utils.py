"""Metrics, configuration I/O, and dataset-specific random seed setup."""
import os
import json
import random
import torch
import math
import numpy as np
from scipy import stats
from matplotlib import pyplot as plt
from scipy.ndimage import generic_filter

def load_config_file(config_file):

    with open(config_file, encoding="utf-8") as stream:
        all_params = json.load(stream)

    if 'result_dir' not in all_params:
        all_params['result_dir'] = 'result'
    
    if 'log_train_results' not in all_params:
        all_params['log_train_results'] = True
    
    if 'soft_label' not in all_params:
        all_params['soft_label'] = None

    if 'postprocess' not in all_params:
        all_params['postprocess'] = {
            'type': None,
            'value': None
        }

    if 'use_instance_norm' not in all_params['encoder_params']:
        all_params['encoder_params']['use_instance_norm'] = False

    if 'detach_decoder' not in all_params['diffusion_params']:
        all_params['diffusion_params']['detach_decoder'] = False

    assert all_params['loss_weights']['encoder_boundary_loss'] == 0

    return all_params




def mode_filter(x, size):
    def modal(P):
        mode = stats.mode(P)
        return mode.mode[0]
    result = generic_filter(x, modal, size)
    return result

############# Modified from ASFormer/MSTCN #################

def read_file(path):
    with open(path, 'r') as f:
        content = f.read()
        f.close()
    return content

def get_labels_start_end_time(frame_wise_labels, bg_class=["background"]):
    labels = []
    starts = []
    ends = []
    last_label = frame_wise_labels[0]
    if frame_wise_labels[0] not in bg_class:
        labels.append(frame_wise_labels[0])
        starts.append(0)
    for i in range(len(frame_wise_labels)):
        if frame_wise_labels[i] != last_label:
            if frame_wise_labels[i] not in bg_class:
                labels.append(frame_wise_labels[i])
                starts.append(i)
            if last_label not in bg_class:
                ends.append(i)
            last_label = frame_wise_labels[i]
    if last_label not in bg_class:
        ends.append(i)
    return labels, starts, ends


def levenstein(p, y, norm=False):
    m_row = len(p)    
    n_col = len(y)
    D = np.zeros([m_row+1, n_col+1], dtype=float)
    for i in range(m_row+1):
        D[i, 0] = i
    for i in range(n_col+1):
        D[0, i] = i
 
    for j in range(1, n_col+1):
        for i in range(1, m_row+1):
            if y[j-1] == p[i-1]:
                D[i, j] = D[i-1, j-1]
            else:
                D[i, j] = min(D[i-1, j] + 1,
                              D[i, j-1] + 1,
                              D[i-1, j-1] + 1)
     
    if norm:
        score = (1 - D[-1, -1]/max(m_row, n_col)) * 100
    else:
        score = D[-1, -1]
 
    return score

 
def edit_score(recognized, ground_truth, norm=True, bg_class=["background"]):
    P, _, _ = get_labels_start_end_time(recognized, bg_class)
    Y, _, _ = get_labels_start_end_time(ground_truth, bg_class)
    return levenstein(P, Y, norm)
 
def f_score(recognized, ground_truth, overlap, bg_class=["background"]):
    p_label, p_start, p_end = get_labels_start_end_time(recognized, bg_class)
    y_label, y_start, y_end = get_labels_start_end_time(ground_truth, bg_class)
 
    tp = 0
    fp = 0
 
    hits = np.zeros(len(y_label))
 
    for j in range(len(p_label)):
        intersection = np.minimum(p_end[j], y_end) - np.maximum(p_start[j], y_start)
        union = np.maximum(p_end[j], y_end) - np.minimum(p_start[j], y_start)
        IoU = (1.0*intersection / union)*([p_label[j] == y_label[x] for x in range(len(y_label))])
        # Get the best scoring segment
        idx = np.array(IoU).argmax()
 
        if IoU[idx] >= overlap and not hits[idx]:
            tp += 1
            hits[idx] = 1
        else:
            fp += 1
    fn = len(y_label) - sum(hits)
    return float(tp), float(fp), float(fn)
 

def func_eval(label_dir, pred_dir, video_list):
    
    overlap = [.1, .25, .5]
    tp, fp, fn = np.zeros(3), np.zeros(3), np.zeros(3)
 
    correct = 0
    total = 0
    edit = 0

    for vid in video_list:
 
        gt_file = os.path.join(label_dir, f'{vid}.txt')
        gt_content = read_file(gt_file).split('\n')[0:-1]
 
        pred_file = os.path.join(pred_dir, f'{vid}.txt')
        pred_content = read_file(pred_file).split('\n')[1].split()
 
        assert(len(gt_content) == len(pred_content))

        for i in range(len(gt_content)):
            total += 1
            if gt_content[i] == pred_content[i]:
                correct += 1

        edit += edit_score(pred_content, gt_content)
 
        for s in range(len(overlap)):
            tp1, fp1, fn1 = f_score(pred_content, gt_content, overlap[s])
            tp[s] += tp1
            fp[s] += fp1
            fn[s] += fn1
     
     
    acc = 100 * float(correct) / total
    edit = (1.0 * edit) / len(video_list)
    f1s = np.array([0, 0 ,0], dtype=float)
    for s in range(len(overlap)):
        precision = tp[s] / float(tp[s] + fp[s])
        recall = tp[s] / float(tp[s] + fn[s])
 
        f1 = 2.0 * (precision * recall) / (precision + recall)
 
        f1 = np.nan_to_num(f1) * 100
        f1s[s] = f1
 
    return acc, edit, f1s


############# Visualization #################

def plot_barcode(class_num, gt=None, pred=None, show=True, save_file=None):

    if class_num <= 10:
        color_map = plt.cm.tab10
    elif class_num > 20:
        color_map = plt.cm.gist_ncar
    else:
        color_map = plt.cm.tab20

    axprops = dict(xticks=[], yticks=[], frameon=False)
    barprops = dict(aspect='auto', cmap=color_map, 
                interpolation='nearest', vmin=0, vmax=class_num-1)

    fig = plt.figure(figsize=(18, 4))

    # a horizontal barcode
    if gt is not None:
        ax1 = fig.add_axes([0, 0.45, 1, 0.2], **axprops)
        ax1.set_title('Ground Truth')
        ax1.imshow(gt.reshape((1, -1)), **barprops)

    if pred is not None:
        ax2 = fig.add_axes([0, 0.15, 1, 0.2], **axprops)
        ax2.set_title('Predicted')
        ax2.imshow(pred.reshape((1, -1)), **barprops)

    if save_file is not None:
        fig.savefig(save_file, dpi=400)
    if show:
        plt.show()

    plt.close(fig)

import os
from pathlib import Path
DATASET = os.environ.get("DPM_DIFF_DATASET", "50salads")
PROFILE_ROOT = Path(__file__).resolve().parent / "profiles" / DATASET


def seed_50salads(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def seed_gtea(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def seed_breakfast(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    np.random.seed(seed)

set_random_seed = {"50salads": seed_50salads, "gtea": seed_gtea, "breakfast": seed_breakfast}[DATASET]


import time, hashlib


def Saladsatomic_save(state, path):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)

def Saladsfinite_guard(model, optimizer, phase):
    entries = [(n, p.grad) for n, p in model.named_parameters() if p.grad is not None] if phase == 'gradient' else list(model.named_parameters())
    if phase != 'gradient':
        entries += [(f'Adam.{i}.{k}', v) for i, s in enumerate(optimizer.state.values()) for k, v in s.items() if torch.is_tensor(v)]
    groups = {}
    for name, value in entries:
        groups.setdefault(str(value.device), []).append((name, value))
    for group in groups.values():
        flags = torch.stack([torch.isfinite(v).all() for n, v in group]).cpu().tolist()
        bad = [n for (n, v), ok in zip(group, flags) if not ok]
        if bad:
            raise FloatingPointError(f'{phase}: {bad}')

def Saladsrecord_video(model, result_dir, epoch, step, video):
    # Per-sample GRN diagnostics are disabled.
    return None

def Saladsrecord_epoch(result_dir, epoch, loss, started):
    row = dict(epoch=epoch, loss=loss, training_seconds=time.monotonic()-started,
               peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved())
    with (Path(result_dir)/'epoch_diagnostics.jsonl').open('a') as f:
        f.write(json.dumps(row, allow_nan=False)+'\n')

def Saladsformal_policy():
    # Use deterministic cuDNN kernels and disable TF32 for convolutions and matmul.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)
    print('Numerical settings: conv/matmul TF32 off; cuDNN deterministic; global deterministic algorithms off', flush=True)

def Saladsrun_identity():
    import hashlib
    return hashlib.sha256((PROFILE_ROOT/'runtime_manifest.json').read_bytes()).hexdigest()

def Saladsfirst_update(model,optimizer,result_dir,epoch,step):
    p=Path(result_dir)/'first_update.json'
    if p.exists():return
    import ops,selective_scan_private_cuda
    assert ops.SCAN_CALLS>0 and ops.GATHER_CALLS>0
    assert Path(selective_scan_private_cuda.__file__).resolve().is_relative_to(Path(__file__).parent)
    row=dict(epoch=epoch,step=step,pid=os.getpid(),parameters=sum(p.numel() for p in model.parameters()),sampling_timesteps=model.sampling_timesteps,scan_calls=ops.SCAN_CALLS,gather_calls=ops.GATHER_CALLS)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(row,indent=2));os.replace(t,p)
    print('FIRST_ADAM_UPDATE',step,flush=True)

def Saladsprotection_state(model,optimizer,epoch,step,generator,video,losses):
    import random,numpy as np
    return dict(experiment_identity=Saladsrun_identity(),model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,step=step,
      rng_state=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),loader_generator=generator.get_state()),
      gradient_accumulation=dict(pending_videos=(step-1)%4,gradients={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}),
      stage='diagnostic_only_before_Adam_not_epoch_resume',video=video,losses={k:float(v.detach()) for k,v in losses.items()})

def Saladsprotected_guard(model,optimizer,phase,result_dir,epoch,step,generator,video,losses):
    try:
        if phase=='loss':
            if not all(bool(torch.isfinite(v).all()) for v in losses.values()):raise FloatingPointError('Nonfinite loss')
        else:Saladsfinite_guard(model,optimizer,phase)
    except BaseException:
        Saladsatomic_save(Saladsprotection_state(model,optimizer,epoch,step,generator,video,losses),Path(result_dir)/('hard_error_'+phase+'.pt'))
        raise

def Saladsbefore_update(model,optimizer,result_dir,epoch,step,generator,video,losses):
    value=torch.stack([p.grad.detach().double().square().sum() for p in model.parameters() if p.grad is not None]).sum().sqrt()
    norm=float(value)
    with (Path(result_dir)/'gradient_updates.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=epoch,step=step,global_gradient_norm=norm))+'\n')
    if not __import__('math').isfinite(norm) or norm>=1000:
        state=Saladsprotection_state(model,optimizer,epoch,step,generator,video,losses);state['global_gradient_norm']=norm
        Saladsatomic_save(state,Path(result_dir)/'severe_gradient_before_update.pt')
        raise FloatingPointError('Global gradient >=1000 or nonfinite; stopped before Adam')

def Breakfastatomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));os.replace(tmp,path)

def Breakfastdigest(x):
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

def Breakfastfinite_guard(model, optimizer, phase, extra=None):
    entries = [(n, p.grad) for n, p in model.named_parameters() if p.grad is not None] if phase == 'gradient' else list(model.named_parameters())
    if phase != 'gradient':
        entries += [(f'Adam.{i}.{k}', v) for i, s in enumerate(optimizer.state.values()) for k, v in s.items() if torch.is_tensor(v)]
    groups = {}
    for name, value in entries:
        groups.setdefault(str(value.device), []).append((name, value))
    for group in groups.values():
        device_flags = torch.stack([torch.isfinite(v).all() for n, v in group])
        if extra is None:flags=device_flags.cpu().tolist()
        else:
            packed=torch.cat([device_flags.to(extra.dtype),extra.reshape(-1)]).cpu().tolist()
            flags=packed[:len(group)];extra_values=packed[len(group):]
        bad = [n for (n, v), ok in zip(group, flags) if not ok]
        if bad:
            raise FloatingPointError(f'{phase}: {bad}')
    return None if extra is None else extra_values

def Breakfastrecord_video(model,result_dir,epoch,step,video,total_loss):
    # One scalar and sample identity; no costly full-parameter diagnostic reductions.
    row=dict(epoch=epoch,step=step,video=video,accumulation_pending=step%4,loss=float(total_loss.detach()))
    with (Path(result_dir)/'training_trace.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')

def Breakfastrecord_first_update(model,optimizer,result_dir,epoch,step):
    path=Path(result_dir)/'first_update.json'
    if not path.exists():
        import ops,selective_scan_private_cuda
        assert ops.SCAN_CALLS>0 and ops.GATHER_CALLS>0
        assert Path(selective_scan_private_cuda.__file__).resolve().is_relative_to(Path(__file__).resolve().parent)
        row=dict(epoch=epoch,completed_update=step//4,videos_seen=step,pid=os.getpid(),model_sha256=Breakfastdigest(model.state_dict()),adam_sha256=Breakfastdigest(optimizer.state_dict()),scan_calls=ops.SCAN_CALLS,gather_calls=ops.GATHER_CALLS,private_scan=selective_scan_private_cuda.__file__,sampling_timesteps=model.sampling_timesteps)
        Breakfastatomic(path,row)
        print('FIRST_ADAM_UPDATE '+json.dumps(row),flush=True)

def Breakfastrun_identity():
    import hashlib
    return hashlib.sha256((PROFILE_ROOT/'startup_manifest.json').read_bytes()).hexdigest()
atomic = {
    "breakfast": Breakfastatomic,
}.get(DATASET)

atomic_save = {
    "50salads": Saladsatomic_save,
    "gtea": Saladsatomic_save,
    "breakfast": Saladsatomic_save,
}.get(DATASET)

before_update = {
    "50salads": Saladsbefore_update,
    "gtea": Saladsbefore_update,
}.get(DATASET)

digest = {
    "breakfast": Breakfastdigest,
}.get(DATASET)

finite_guard = {
    "50salads": Saladsfinite_guard,
    "gtea": Saladsfinite_guard,
    "breakfast": Breakfastfinite_guard,
}.get(DATASET)

first_update = {
    "50salads": Saladsfirst_update,
    "gtea": Saladsfirst_update,
}.get(DATASET)

formal_policy = {
    "50salads": Saladsformal_policy,
    "gtea": Saladsformal_policy,
    "breakfast": Saladsformal_policy,
}.get(DATASET)

protected_guard = {
    "50salads": Saladsprotected_guard,
    "gtea": Saladsprotected_guard,
}.get(DATASET)

protection_state = {
    "50salads": Saladsprotection_state,
    "gtea": Saladsprotection_state,
}.get(DATASET)

record_epoch = {
    "50salads": Saladsrecord_epoch,
    "gtea": Saladsrecord_epoch,
    "breakfast": Saladsrecord_epoch,
}.get(DATASET)

record_first_update = {
    "breakfast": Breakfastrecord_first_update,
}.get(DATASET)

record_video = {
    "50salads": Saladsrecord_video,
    "gtea": Saladsrecord_video,
    "breakfast": Breakfastrecord_video,
}.get(DATASET)

run_identity = {
    "50salads": Saladsrun_identity,
    "gtea": Saladsrun_identity,
    "breakfast": Breakfastrun_identity,
}.get(DATASET)


"""Observations only for finite anomalies; no clipping or optimizer changes."""
import os,json,math,statistics,shutil
from pathlib import Path
import torch


class SustainedDeterioration(RuntimeError):
    pass

def rms(values):
    values=list(values)
    if not values:return torch.zeros((),device='cuda')
    return torch.stack([torch.linalg.vector_norm(x.detach(),dtype=torch.float64).square() for x in values]).sum().div(sum(x.numel() for x in values)).sqrt()

def gradient_norm(model):
    gs=[p.grad for p in model.parameters() if p.grad is not None]
    return torch.stack([torch.linalg.vector_norm(g.detach(),dtype=torch.float64).square() for g in gs]).sum().sqrt()

class Monitor:
    def __init__(self,folder,state=None):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.state=state or dict(updates=0,ema=None,epochs=[],evaluations=[],episode=None)
        self.ce=[];self.epoch_flag=False;self.snapshot_epoch=None
    def emit(self,kind,row):
        with (self.folder/(kind+'.jsonl')).open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
    def begin_epoch(self):self.ce=[];self.epoch_flag=False
    def video(self,ce):self.ce.append(float(ce))
    def before_update(self,model,opt,epoch,step,norm,snapshot):
        s=self.state;s['updates']+=1;ema=s['ema']
        flag=norm>=1000 or (s['updates']>20 and ema is not None and norm>max(100,20*ema))
        self.emit('updates',dict(epoch=epoch,step=step,update=s['updates'],gradient_norm=norm,anomaly=flag))
        if not flag:
            s['ema']=norm if ema is None else .99*ema+.01*norm
            return
        self.epoch_flag=True
        if s['episode'] is None:
            prior=[x for x in s['epochs'] if x['normal']][-5:]
            ev=s['evaluations'][-1] if s['evaluations'] else None
            s['episode']=dict(epoch=epoch,step=step,reference_epochs=prior,reference_evaluation=ev,ce_streak=0,adam_streak=0,eval_streak=0)
            latest=self.folder/'latest.pt'
            if latest.exists():
                dest=self.folder/'protected_before_anomaly.pt'
                if not dest.exists():os.link(latest,dest)
        if self.snapshot_epoch!=epoch:
            details={}
            for prefix in ['encoder.conv_1x1','encoder.encoder.patch_path','encoder.encoder.layers','encoder.conv_out','decoder']:
                ps=[p for n,p in model.named_parameters() if n.startswith(prefix)]
                gs=[p.grad for p in ps if p.grad is not None]
                if ps:details[prefix]=dict(parameter_rms=float(rms(ps).cpu()),gradient_norm=float(torch.stack([torch.linalg.vector_norm(g.detach(),dtype=torch.float64).square() for g in gs]).sum().sqrt().cpu()) if gs else 0.)
            details['adam']={k:float(rms(st[k] for st in opt.state.values() if k in st).cpu()) for k in ['exp_avg','exp_avg_sq']}
            self.emit('anomalies',dict(epoch=epoch,step=step,gradient_norm=norm,modules=details,action='record_then_continue_update'))
            state=snapshot();state.update(resume_allowed=False,snapshot_phase='before_optimizer_step',health_monitor=s)
            atomic_save(state,self.folder/f'anomaly_epoch-{epoch}.pt');self.snapshot_epoch=epoch
    def end_epoch(self,opt,epoch):
        moments=torch.stack([rms(st[k] for st in opt.state.values() if k in st) for k in ['exp_avg','exp_avg_sq']]).cpu().tolist()
        row=dict(epoch=epoch,decoder_ce=statistics.mean(self.ce),adam_first_rms=moments[0],adam_second_rms=moments[1],normal=not self.epoch_flag)
        ep=self.state['episode']
        if ep:
            prior=ep['reference_epochs']
            if len(prior)==5:
                ce=statistics.median(x['decoder_ce'] for x in prior);adam=statistics.median(x['adam_second_rms'] for x in prior)
                ep['ce_streak']=ep['ce_streak']+1 if row['decoder_ce']>3*ce and row['decoder_ce']-ce>=.2 else 0
                ep['adam_streak']=ep['adam_streak']+1 if row['adam_second_rms']>10*max(adam,1e-30) else 0
                if ep['ce_streak'] or ep['adam_streak']:row['normal']=False
        self.state['epochs'].append(row);self.emit('health_epochs',row)
    def evaluation(self,epoch,metrics):
        avg=sum(float(metrics[k]) for k in ['F1@10','F1@25','F1@50','Edit','Acc'])/5
        row=dict(epoch=epoch,Avg=avg);self.state['evaluations'].append(row);ep=self.state['episode']
        if ep and epoch>=ep['epoch'] and ep['reference_evaluation'] is not None:
            ep['eval_streak']=ep['eval_streak']+1 if avg<=ep['reference_evaluation']['Avg']-10 else 0
        self.emit('health_evaluations',row)
    def must_pause(self):
        ep=self.state['episode']
        return ep is not None and len(ep['reference_epochs'])==5 and ep['reference_evaluation'] is not None and ep['ce_streak']>=3 and ep['adam_streak']>=3 and ep['eval_streak']>=2
    def save_latest(self,state):
        state.update(health_monitor=self.state,resume_allowed=not self.must_pause(),boundary_implementation='fp32_logdomain_exclusive_complement_v1',decoder_class_weight=False)
        latest=self.folder/'latest.pt'
        if self.state['epochs'][-1]['normal'] and not self.must_pause():
            if latest.exists():
                for i in [3,2]:
                    src=self.folder/f'normal_latest_{i-1}.pt';dest=self.folder/f'normal_latest_{i}.pt'
                    if src.exists():os.replace(src,dest)
                # Copy the last certified normal version, not an anomalous latest.
                normal=self.folder/'last_normal.pt'
                if normal.exists():os.link(normal,self.folder/'normal_latest_1.pt')
            atomic_save(state,latest)
            normal=self.folder/'last_normal.pt';temp=self.folder/'last_normal.pt.tmp'
            if temp.exists():temp.unlink()
            os.link(latest,temp);os.replace(temp,normal)
        else:atomic_save(state,latest)
        if self.must_pause():
            state['resume_allowed']=False;atomic_save(state,self.folder/'sustained_deterioration.pt')
            raise SustainedDeterioration('SustainedDeterioration: CE + Adam + two scheduled evaluations; manual review required')
