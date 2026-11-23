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


def finite_guard(model, optimizer, phase, extra=None):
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


def record_video(model,result_dir,epoch,step,video,total_loss):
    # One scalar and sample identity; no costly full-parameter diagnostic reductions.
    row=dict(epoch=epoch,step=step,video=video,accumulation_pending=step%4,loss=float(total_loss.detach()))
    with (Path(result_dir)/'training_trace.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')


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


def record_first_update(model,optimizer,result_dir,epoch,step):
    path=Path(result_dir)/'first_update.json'
    if not path.exists():
        from common import atomic,digest
        import deterministic_backend,regular_gather,selective_scan_private_cuda
        assert deterministic_backend.CALLS>0 and regular_gather.CALLS>0
        assert Path(selective_scan_private_cuda.__file__).resolve().is_relative_to(Path(__file__).resolve().parent)
        row=dict(epoch=epoch,completed_update=step//4,videos_seen=step,pid=os.getpid(),model_sha256=digest(model.state_dict()),adam_sha256=digest(optimizer.state_dict()),scan_calls=deterministic_backend.CALLS,gather_calls=regular_gather.CALLS,private_scan=selective_scan_private_cuda.__file__,sampling_timesteps=model.sampling_timesteps)
        atomic(path,row)
        print('FIRST_ADAM_UPDATE '+json.dumps(row),flush=True)


def run_identity():
    import hashlib
    return hashlib.sha256((Path(__file__).resolve().parent/'startup_manifest.json').read_bytes()).hexdigest()
