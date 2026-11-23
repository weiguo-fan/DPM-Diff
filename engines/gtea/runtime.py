"""Persistence and detached diagnostics only; no optimization-policy changes."""
import json
import os
import time
from pathlib import Path
import torch


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def finite_guard(model, optimizer, phase):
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


def record_video(model, result_dir, epoch, step, video):
    # Detailed per-sample GRN diagnostics permanently disabled (2026-11-04).
    return None


def record_epoch(result_dir, epoch, loss, started):
    row = dict(epoch=epoch, loss=loss, training_seconds=time.monotonic()-started,
               peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved())
    with (Path(result_dir)/'epoch_diagnostics.jsonl').open('a') as f:
        f.write(json.dumps(row, allow_nan=False)+'\n')


def formal_policy():
    # Match the frozen RepeatB utils.set_random_seed, including conv TF32 off.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)
    print('RepeatB numerical policy: conv/matmul TF32 off; cuDNN deterministic; global deterministic algorithms off', flush=True)



def run_identity():
    import hashlib
    return hashlib.sha256((Path(__file__).parent/'runtime_manifest.json').read_bytes()).hexdigest()

def first_update(model,optimizer,result_dir,epoch,step):
    p=Path(result_dir)/'first_update.json'
    if p.exists():return
    import deterministic_backend,regular_gather,selective_scan_private_cuda
    assert deterministic_backend.CALLS>0 and regular_gather.CALLS>0
    assert Path(selective_scan_private_cuda.__file__).resolve().is_relative_to(Path(__file__).parent)
    row=dict(epoch=epoch,step=step,pid=os.getpid(),parameters=sum(p.numel() for p in model.parameters()),sampling_timesteps=model.sampling_timesteps,scan_calls=deterministic_backend.CALLS,gather_calls=regular_gather.CALLS)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(row,indent=2));os.replace(t,p)
    print('FIRST_ADAM_UPDATE',step,flush=True)

def protection_state(model,optimizer,epoch,step,generator,video,losses):
    import random,numpy as np
    return dict(experiment_identity=run_identity(),model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,step=step,
      rng_state=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),loader_generator=generator.get_state()),
      gradient_accumulation=dict(pending_videos=(step-1)%4,gradients={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None}),
      stage='diagnostic_only_before_Adam_not_epoch_resume',video=video,losses={k:float(v.detach()) for k,v in losses.items()})

def protected_guard(model,optimizer,phase,result_dir,epoch,step,generator,video,losses):
    try:
        if phase=='loss':
            if not all(bool(torch.isfinite(v).all()) for v in losses.values()):raise FloatingPointError('Nonfinite loss')
        else:finite_guard(model,optimizer,phase)
    except BaseException:
        atomic_save(protection_state(model,optimizer,epoch,step,generator,video,losses),Path(result_dir)/('hard_error_'+phase+'.pt'))
        raise

def before_update(model,optimizer,result_dir,epoch,step,generator,video,losses):
    value=torch.stack([p.grad.detach().double().square().sum() for p in model.parameters() if p.grad is not None]).sum().sqrt()
    norm=float(value)
    with (Path(result_dir)/'gradient_updates.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=epoch,step=step,global_gradient_norm=norm))+'\n')
    if not __import__('math').isfinite(norm) or norm>=1000:
        state=protection_state(model,optimizer,epoch,step,generator,video,losses);state['global_gradient_norm']=norm
        atomic_save(state,Path(result_dir)/'severe_gradient_before_update.pt')
        raise FloatingPointError('Global gradient >=1000 or nonfinite; stopped before Adam')
