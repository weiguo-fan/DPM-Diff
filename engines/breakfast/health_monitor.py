"""Observations only for finite anomalies; no clipping or optimizer changes."""
import os,json,math,statistics,shutil
from pathlib import Path
import torch
from runtime import atomic_save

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
