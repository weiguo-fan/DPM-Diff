"""Training and evaluation, retaining each dataset's accumulation and resume protocol."""
import os, sys, json, copy, random, time, argparse
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
from utils import DATASET
if __name__ == '__main__' and os.environ.get('LDF_REPLACEMENT_MANUAL_LAUNCH') != '1':
    raise SystemExit('Use train.py with --dataset, --seed, --split, and --device.')
if DATASET == '50salads':
    os.environ['MAMBA_DECODER_VARIANT'] = 'M1'
if os.environ.get('REPRO_BACKEND') == 'deterministic':
    from ops import activate
    activate()
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from scipy.ndimage import median_filter
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from dataset import restore_full_sequence, get_data_dict, VideoFeatureDataset
from model import ASDiffusionModel
from utils import (load_config_file, func_eval, set_random_seed, get_labels_start_end_time,
    mode_filter, atomic_save, finite_guard, record_video, record_epoch, formal_policy,
    protected_guard, before_update, first_update, run_identity, record_first_update,
    Monitor, gradient_norm, SustainedDeterioration)


def capture_rng_state(loader_generator):
    """Capture every stochastic source needed for exact epoch-boundary resume."""
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all(),
        'loader_generator': loader_generator.get_state(),
    }

def restore_rng_state(state, loader_generator):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])
    loader_generator.set_state(state['loader_generator'])

def capture_gradient_state(model, step, batch_size):
    pending = (step - 1) % batch_size
    return {'pending_videos': pending,
            'gradients': {n: p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None} if pending else {}}

def restore_gradient_state(model, state, step, batch_size):
    pending = (step - 1) % batch_size
    if state is None:
        if pending:raise RuntimeError('Incomplete gradient accumulation checkpoint has no saved gradients')
        return
    if state['pending_videos'] != pending:raise RuntimeError('Gradient accumulation phase mismatch')
    parameters=dict(model.named_parameters())
    for p in parameters.values():p.grad=None
    for n,g in state['gradients'].items():
        if n not in parameters or g.shape!=parameters[n].shape:raise RuntimeError('Saved gradient name/shape mismatch: '+n)
        if not torch.isfinite(g).all():raise FloatingPointError('Nonfinite saved gradient: '+n)
        parameters[n].grad=g.to(device=parameters[n].device,dtype=parameters[n].dtype).clone()

class SaladsTrainer:
    def __init__(self, encoder_params, decoder_params, diffusion_params, 
        event_list, sample_rate, temporal_aug, set_sampling_seed, postprocess, device):

        self.device = device
        self.num_classes = len(event_list)
        self.encoder_params = encoder_params
        self.decoder_params = decoder_params
        self.event_list = event_list
        self.sample_rate = sample_rate
        self.temporal_aug = temporal_aug
        self.set_sampling_seed = set_sampling_seed
        self.postprocess = postprocess

        self.model = ASDiffusionModel(encoder_params, decoder_params, diffusion_params, self.num_classes, self.device)
        print('Model Size: ', sum(p.numel() for p in self.model.parameters()))

    def train(self, train_train_dataset, train_test_dataset, test_test_dataset, loss_weights, class_weighting, soft_label,
              num_epochs, batch_size, learning_rate, weight_decay, label_dir, result_dir, log_freq, log_train_results=True,
              random_seed=12345):

        device = self.device
        self.model.to(device)

        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        optimizer.zero_grad()
        if len(train_train_dataset) % batch_size != 0:
            raise ValueError("Complete epoch-boundary persistence requires the original four-video accumulation to finish")

        restore_epoch = -1
        step = 1
        saved_rng_state = None

        if os.path.exists(result_dir):
            if 'latest.pt' in os.listdir(result_dir):
                if os.path.getsize(os.path.join(result_dir, 'latest.pt')) > 0:
                    saved_state = torch.load(os.path.join(result_dir, 'latest.pt'))
                    if saved_state.get('experiment_identity')!=run_identity() or saved_state.get('result_name')!=Path(result_dir).name:raise RuntimeError('Resume identity mismatch')
                    self.model.load_state_dict(saved_state['model'])
                    optimizer.load_state_dict(saved_state['optimizer'])
                    restore_epoch = saved_state['epoch']
                    step = saved_state['step']
                    saved_rng_state = saved_state.get('rng_state')
                    if saved_rng_state is None:
                        raise RuntimeError('Refusing non-exact resume: latest.pt has no rng_state')

        if class_weighting:
            class_weights = train_train_dataset.get_class_weights()
            class_weights = torch.from_numpy(class_weights).float().to(device)
            ce_criterion = nn.CrossEntropyLoss(ignore_index=-100, weight=class_weights, reduction='none')
        else:
            ce_criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction='none')

        bce_criterion = nn.BCELoss(reduction='none')
        mse_criterion = nn.MSELoss(reduction='none')
        
        def seed_worker(worker_id):
            worker_seed = torch.initial_seed() % 2**32
            random.seed(worker_seed)
            np.random.seed(worker_seed)

        generator = torch.Generator()
        generator.manual_seed(random_seed)
        if saved_rng_state is not None:
            restore_rng_state(saved_rng_state, generator)
        train_train_loader = torch.utils.data.DataLoader(
            train_train_dataset, batch_size=1, shuffle=True, num_workers=4,
            worker_init_fn=seed_worker, generator=generator)
        
        if result_dir:
            if not os.path.exists(result_dir):
                os.makedirs(result_dir)
            logger = SummaryWriter(result_dir)
        
        for epoch in range(restore_epoch+1, num_epochs):

            self.model.train()
            epoch_started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            
            epoch_running_loss = 0
            
            for _, data in enumerate(train_train_loader):

                feature, label, boundary, video = data
                feature, label, boundary = feature.to(device), label.to(device), boundary.to(device)
                
                loss_dict = self.model.get_training_loss(feature, 
                    event_gt=F.one_hot(label.long(), num_classes=self.num_classes).permute(0, 2, 1),
                    boundary_gt=boundary,
                    encoder_ce_criterion=ce_criterion, 
                    encoder_mse_criterion=mse_criterion,
                    encoder_boundary_criterion=bce_criterion,
                    decoder_ce_criterion=ce_criterion,
                    decoder_mse_criterion=mse_criterion,
                    decoder_boundary_criterion=bce_criterion,
                    soft_label=soft_label
                )

                # ##############
                # # feature    torch.Size([1, F, T])
                # # label      torch.Size([1, T])
                # # boundary   torch.Size([1, 1, T])
                # # output    torch.Size([1, C, T]) 
                # ##################

                total_loss = 0

                for k,v in loss_dict.items():
                    total_loss += loss_weights[k] * v

                if result_dir:
                    for k,v in loss_dict.items():
                        logger.add_scalar(f'Train-{k}', loss_weights[k] * v.item() / batch_size, step)
                    logger.add_scalar('Train-Total', total_loss.item() / batch_size, step)

                protected_guard(self.model,optimizer,'loss',result_dir,epoch,step,generator,video,loss_dict)
                total_loss /= batch_size
                total_loss.backward()
                protected_guard(self.model,optimizer,'gradient',result_dir,epoch,step,generator,video,loss_dict)
                record_video(self.model, result_dir, epoch, step, video)
                with (Path(result_dir)/'losses.jsonl').open('a') as f:f.write(__import__('json').dumps(dict(epoch=epoch,step=step,video=video,losses={k:float(v.detach()) for k,v in loss_dict.items()}))+'\n')
        
                epoch_running_loss += total_loss.item()
                
                if step % batch_size == 0:
                    before_update(self.model,optimizer,result_dir,epoch,step,generator,video,loss_dict)
                    optimizer.step()
                    protected_guard(self.model,optimizer,'parameter',result_dir,epoch,step,generator,video,loss_dict)
                    optimizer.zero_grad()
                    first_update(self.model,optimizer,result_dir,epoch,step)

                step += 1
                
            epoch_running_loss /= len(train_train_dataset)

            print(f'Epoch {epoch} - Running Loss {epoch_running_loss}')
            record_epoch(result_dir, epoch, epoch_running_loss, epoch_started)
        
            if epoch % log_freq == 0:

                if result_dir:

                    atomic_save(self.model.state_dict(), f'{result_dir}/epoch-{epoch}.model')
        
                # for mode in ['encoder', 'decoder-noagg', 'decoder-agg']:
                for mode in ['decoder-agg']: # Default: decoder-agg. The results of decoder-noagg are similar

                    test_result_dict = self.test(
                        test_test_dataset, mode, device, label_dir,
                        result_dir=os.path.join(result_dir, "predictions", f"epoch-{epoch}"), model_path=None)

                    if result_dir:
                        for k,v in test_result_dict.items():
                            logger.add_scalar(f'Test-{mode}-{k}', v, epoch)

                        np.save(os.path.join(result_dir, 
                            f'test_results_{mode}_epoch{epoch}.npy'), test_result_dict)

                    for k,v in test_result_dict.items():
                        print(f'Epoch {epoch} - {mode}-Test-{k} {v}')


                    np.save(os.path.join(result_dir,f'test_results_encoder_epoch{epoch}.npy'),self.last_encoder_metrics)

                    if log_train_results:

                        train_result_dict = self.test(
                            train_test_dataset, mode, device, label_dir,
                            result_dir=result_dir, model_path=None)

                        if result_dir:
                            for k,v in train_result_dict.items():
                                logger.add_scalar(f'Train-{mode}-{k}', v, epoch)

                            np.save(os.path.join(result_dir, 
                                f'train_results_{mode}_epoch{epoch}.npy'), train_result_dict)
                            
                        for k,v in train_result_dict.items():
                            print(f'Epoch {epoch} - {mode}-Train-{k} {v}')

            # Save every completed epoch, after any evaluation; no pending gradients.
            if result_dir:
                if (step - 1) % batch_size:
                    raise RuntimeError('Refuse latest with incomplete gradient accumulation')
                state = {
                    'experiment_identity':run_identity(),'result_name':Path(result_dir).name,
                    'model': self.model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'step': step,
                    'rng_state': capture_rng_state(generator),
                    'gradient_accumulation': {'pending_videos': 0, 'gradients': {}},
                }
                atomic_save(state, os.path.join(result_dir, 'latest.pt'))

        if result_dir:
            logger.close()

    def test_single_video(self, video_idx, test_dataset, mode, device, model_path=None):  
        
        assert(test_dataset.mode == 'test')
        assert(mode in ['encoder', 'decoder-noagg', 'decoder-agg'])
        assert(self.postprocess['type'] in ['median', 'mode', 'purge', None])


        self.model.eval()
        self.model.to(device)

        if model_path:
            self.model.load_state_dict(torch.load(model_path))

        if self.set_sampling_seed:
            seed = video_idx
        else:
            seed = None
            
        with torch.no_grad():

            feature, label, _, video = test_dataset[video_idx]

            # feature:   [torch.Size([1, F, Sampled T])]
            # label:     torch.Size([1, Original T])
            # output: [torch.Size([1, C, Sampled T])]

            if mode == 'encoder':
                output = [self.model.encoder(feature[i].to(device)) 
                       for i in range(len(feature))] # output is a list of tuples
                output = [F.softmax(i, 1).cpu() for i in output]
                left_offset = self.sample_rate // 2
                right_offset = (self.sample_rate - 1) // 2

            if mode == 'decoder-agg':
                encoder_outputs=[]
                hook=self.model.encoder.register_forward_hook(lambda module,args,out:encoder_outputs.append(F.softmax(out[0].detach(),1).cpu()))
                try:
                    output=[self.model.ddim_sample(feature[i].to(device),seed) for i in range(len(feature))]
                finally:hook.remove()
                minimum=min(value.shape[-1] for value in encoder_outputs)
                encoder_probability=torch.cat([value[:,:,:minimum] for value in encoder_outputs],0).mean(0).numpy()
                filtered=np.zeros_like(encoder_probability)
                for c in range(encoder_probability.shape[0]):filtered[c]=median_filter(encoder_probability[c],size=self.postprocess['value'])
                filtered=filtered/filtered.sum(0,keepdims=True)
                self._encoder_prediction=restore_full_sequence(np.argmax(filtered,0),full_len=label.shape[-1],left_offset=self.sample_rate//2,right_offset=(self.sample_rate-1)//2,sample_rate=self.sample_rate)

                output = [i.cpu() for i in output]
                left_offset = self.sample_rate // 2
                right_offset = (self.sample_rate - 1) // 2

            if mode == 'decoder-noagg':  # temporal aug must be true
                output = [self.model.ddim_sample(feature[len(feature)//2].to(device), seed)] # output is a list of tuples
                output = [i.cpu() for i in output]
                left_offset = self.sample_rate // 2
                right_offset = 0

            assert(output[0].shape[0] == 1)

            min_len = min([i.shape[2] for i in output])
            output = [i[:,:,:min_len] for i in output]
            output = torch.cat(output, 0)  # torch.Size([sample_rate, C, T])
            output = output.mean(0).numpy()

            if self.postprocess['type'] == 'median': # before restoring full sequence
                smoothed_output = np.zeros_like(output)
                for c in range(output.shape[0]):
                    smoothed_output[c] = median_filter(output[c], size=self.postprocess['value'])
                output = smoothed_output / smoothed_output.sum(0, keepdims=True)

            output = np.argmax(output, 0)

            output = restore_full_sequence(output, 
                full_len=label.shape[-1], 
                left_offset=left_offset, 
                right_offset=right_offset, 
                sample_rate=self.sample_rate
            )

            if self.postprocess['type'] == 'mode': # after restoring full sequence
                output = mode_filter(output, self.postprocess['value'])

            if self.postprocess['type'] == 'purge':

                trans, starts, ends = get_labels_start_end_time(output)
                
                for e in range(0, len(trans)):
                    duration = ends[e] - starts[e]
                    if duration <= self.postprocess['value']:
                        
                        if e == 0:
                            output[starts[e]:ends[e]] = trans[e+1]
                        elif e == len(trans) - 1:
                            output[starts[e]:ends[e]] = trans[e-1]
                        else:
                            mid = starts[e] + duration // 2
                            output[starts[e]:mid] = trans[e-1]
                            output[mid:ends[e]] = trans[e+1]

            label = label.squeeze(0).cpu().numpy()

            assert(output.shape == label.shape)
            
            return video, output, label

    def test(self, test_dataset, mode, device, label_dir, result_dir=None, model_path=None):
        
        assert(test_dataset.mode == 'test')

        self.model.eval()
        self.model.to(device)

        if model_path:
            self.model.load_state_dict(torch.load(model_path))
        
        with torch.no_grad():

            for video_idx in tqdm(range(len(test_dataset))):
                
                video, pred, label = self.test_single_video(
                    video_idx, test_dataset, mode, device, model_path)

                if mode=='decoder-agg':
                    folder=Path(result_dir)/'encoder_prediction';folder.mkdir(parents=True,exist_ok=True)
                    labels=[self.event_list[int(i)] for i in self._encoder_prediction]
                    (folder/f'{video}.txt').write_text('### Frame level recognition: ###\n'+' '.join(labels))
                pred = [self.event_list[int(i)] for i in pred]
                
                if not os.path.exists(os.path.join(result_dir, 'prediction')):
                    os.makedirs(os.path.join(result_dir, 'prediction'))

                file_name = os.path.join(result_dir, 'prediction', f'{video}.txt')
                file_ptr = open(file_name, 'w')
                file_ptr.write('### Frame level recognition: ###\n')
                file_ptr.write(' '.join(pred))
                file_ptr.close()

        acc, edit, f1s = func_eval(
            label_dir, os.path.join(result_dir, 'prediction'), test_dataset.video_list)

        result_dict = {
            'Acc': acc,
            'Edit': edit,
            'F1@10': f1s[0],
            'F1@25': f1s[1],
            'F1@50': f1s[2]
        }
        
        if mode=='decoder-agg':
            ea,ee,ef=func_eval(label_dir,str(Path(result_dir)/'encoder_prediction'),test_dataset.video_list)
            self.last_encoder_metrics=dict(Acc=ea,Edit=ee,**{'F1@10':ef[0],'F1@25':ef[1],'F1@50':ef[2]})
            (Path(result_dir)/'encoder_metrics.json').write_text(json.dumps(self.last_encoder_metrics,default=lambda x:float(x),allow_nan=False))
        return result_dict



class GTEATrainer(SaladsTrainer):
    def train(self, train_train_dataset, train_test_dataset, test_test_dataset, loss_weights, class_weighting, soft_label,
              num_epochs, batch_size, learning_rate, weight_decay, label_dir, result_dir, log_freq, log_train_results=True,
              random_seed=12345):

        device = self.device
        self.model.to(device)

        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        optimizer.zero_grad()

        restore_epoch = -1
        step = 1
        saved_rng_state = None

        if os.path.exists(result_dir):
            if 'latest.pt' in os.listdir(result_dir):
                if os.path.getsize(os.path.join(result_dir, 'latest.pt')) > 0:
                    saved_state = torch.load(os.path.join(result_dir, 'latest.pt'))
                    if saved_state.get('experiment_identity')!=run_identity():raise RuntimeError('Resume identity mismatch')
                    if saved_state.get('result_name')!=Path(result_dir).name:raise RuntimeError('Resume fold identity mismatch')
                    self.model.load_state_dict(saved_state['model'])
                    optimizer.load_state_dict(saved_state['optimizer'])
                    restore_epoch = saved_state['epoch']
                    step = saved_state['step']
                    saved_rng_state = saved_state.get('rng_state')
                    restore_gradient_state(self.model, saved_state.get('gradient_accumulation'), step, batch_size)
                    if saved_rng_state is None:
                        raise RuntimeError('Refusing non-exact resume: latest.pt has no rng_state')

        if class_weighting:
            class_weights = train_train_dataset.get_class_weights()
            class_weights = torch.from_numpy(class_weights).float().to(device)
            ce_criterion = nn.CrossEntropyLoss(ignore_index=-100, weight=class_weights, reduction='none')
        else:
            ce_criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction='none')

        bce_criterion = nn.BCELoss(reduction='none')
        mse_criterion = nn.MSELoss(reduction='none')
        
        def seed_worker(worker_id):
            worker_seed = torch.initial_seed() % 2**32
            random.seed(worker_seed)
            np.random.seed(worker_seed)

        generator = torch.Generator()
        generator.manual_seed(random_seed)
        if saved_rng_state is not None:
            restore_rng_state(saved_rng_state, generator)
        train_train_loader = torch.utils.data.DataLoader(
            train_train_dataset, batch_size=1, shuffle=True, num_workers=4,
            worker_init_fn=seed_worker, generator=generator)
        
        if result_dir:
            if not os.path.exists(result_dir):
                os.makedirs(result_dir)
            logger = SummaryWriter(result_dir)
        
        for epoch in range(restore_epoch+1, num_epochs):

            self.model.train()
            epoch_started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            
            epoch_running_loss = 0
            
            for _, data in enumerate(train_train_loader):

                feature, label, boundary, video = data
                feature, label, boundary = feature.to(device), label.to(device), boundary.to(device)
                
                loss_dict = self.model.get_training_loss(feature, 
                    event_gt=F.one_hot(label.long(), num_classes=self.num_classes).permute(0, 2, 1),
                    boundary_gt=boundary,
                    encoder_ce_criterion=ce_criterion, 
                    encoder_mse_criterion=mse_criterion,
                    encoder_boundary_criterion=bce_criterion,
                    decoder_ce_criterion=ce_criterion,
                    decoder_mse_criterion=mse_criterion,
                    decoder_boundary_criterion=bce_criterion,
                    soft_label=soft_label
                )

                # ##############
                # # feature    torch.Size([1, F, T])
                # # label      torch.Size([1, T])
                # # boundary   torch.Size([1, 1, T])
                # # output    torch.Size([1, C, T]) 
                # ##################

                total_loss = 0

                for k,v in loss_dict.items():
                    total_loss += loss_weights[k] * v

                if result_dir:
                    for k,v in loss_dict.items():
                        logger.add_scalar(f'Train-{k}', loss_weights[k] * v.item() / batch_size, step)
                    logger.add_scalar('Train-Total', total_loss.item() / batch_size, step)

                protected_guard(self.model,optimizer,'loss',result_dir,epoch,step,generator,video,loss_dict)
                total_loss /= batch_size
                total_loss.backward()
                if step==1:print('FIRST_FINITE_LOSS_DIV4',total_loss.item(),flush=True)
                protected_guard(self.model,optimizer,'gradient',result_dir,epoch,step,generator,video,loss_dict)
                record_video(self.model, result_dir, epoch, step, video)
                with (Path(result_dir)/'losses.jsonl').open('a') as f:f.write(__import__('json').dumps(dict(epoch=epoch,step=step,video=video,losses={k:float(v.detach()) for k,v in loss_dict.items()}))+'\n')
        
                epoch_running_loss += total_loss.item()
                
                if step % batch_size == 0:
                    before_update(self.model,optimizer,result_dir,epoch,step,generator,video,loss_dict)
                    optimizer.step()
                    protected_guard(self.model,optimizer,'parameter',result_dir,epoch,step,generator,video,loss_dict)
                    optimizer.zero_grad()
                    first_update(self.model,optimizer,result_dir,epoch,step)

                step += 1
                
            epoch_running_loss /= len(train_train_dataset)

            print(f'Epoch {epoch} - Running Loss {epoch_running_loss}')
            record_epoch(result_dir, epoch, epoch_running_loss, epoch_started)
        
            if epoch % log_freq == 0:

                if result_dir:

                    atomic_save(self.model.state_dict(), f'{result_dir}/epoch-{epoch}.model')
        
                # for mode in ['encoder', 'decoder-noagg', 'decoder-agg']:
                for mode in ['decoder-agg']: # Default: decoder-agg. The results of decoder-noagg are similar

                    test_result_dict = self.test(
                        test_test_dataset, mode, device, label_dir,
                        result_dir=os.path.join(result_dir, "predictions", f"epoch-{epoch}"), model_path=None)

                    if result_dir:
                        for k,v in test_result_dict.items():
                            logger.add_scalar(f'Test-{mode}-{k}', v, epoch)

                        np.save(os.path.join(result_dir, 
                            f'test_results_{mode}_epoch{epoch}.npy'), test_result_dict)

                    for k,v in test_result_dict.items():
                        print(f'Epoch {epoch} - {mode}-Test-{k} {v}')


                    if log_train_results:

                        train_result_dict = self.test(
                            train_test_dataset, mode, device, label_dir,
                            result_dir=result_dir, model_path=None)

                        if result_dir:
                            for k,v in train_result_dict.items():
                                logger.add_scalar(f'Train-{mode}-{k}', v, epoch)

                            np.save(os.path.join(result_dir, 
                                f'train_results_{mode}_epoch{epoch}.npy'), train_result_dict)
                            
                        for k,v in train_result_dict.items():
                            print(f'Epoch {epoch} - {mode}-Train-{k} {v}')

            # Save every completed epoch, after any evaluation; no pending gradients.
            if result_dir:
                state = {
                    'result_name': Path(result_dir).name,
                    'experiment_identity': run_identity(),
                    'model': self.model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'step': step,
                    'rng_state': capture_rng_state(generator),
                    'gradient_accumulation': capture_gradient_state(self.model, step, batch_size),
                }
                atomic_save(state, os.path.join(result_dir, 'latest.pt'))

        if result_dir:
            logger.close()

    def test_single_video(self, video_idx, test_dataset, mode, device, model_path=None):  
        
        assert(test_dataset.mode == 'test')
        assert(mode in ['encoder', 'decoder-noagg', 'decoder-agg'])
        assert(self.postprocess['type'] in ['median', 'mode', 'purge', None])


        self.model.eval()
        self.model.to(device)

        if model_path:
            self.model.load_state_dict(torch.load(model_path))

        if self.set_sampling_seed:
            seed = video_idx
        else:
            seed = None
            
        with torch.no_grad():

            feature, label, _, video = test_dataset[video_idx]

            # feature:   [torch.Size([1, F, Sampled T])]
            # label:     torch.Size([1, Original T])
            # output: [torch.Size([1, C, Sampled T])]

            if mode == 'encoder':
                output = [self.model.encoder(feature[i].to(device)) 
                       for i in range(len(feature))] # output is a list of tuples
                output = [F.softmax(i, 1).cpu() for i in output]
                left_offset = self.sample_rate // 2
                right_offset = (self.sample_rate - 1) // 2

            if mode == 'decoder-agg':
                output = [self.model.ddim_sample(feature[i].to(device), seed) 
                           for i in range(len(feature))] # output is a list of tuples
                output = [i.cpu() for i in output]
                left_offset = self.sample_rate // 2
                right_offset = (self.sample_rate - 1) // 2

            if mode == 'decoder-noagg':  # temporal aug must be true
                output = [self.model.ddim_sample(feature[len(feature)//2].to(device), seed)] # output is a list of tuples
                output = [i.cpu() for i in output]
                left_offset = self.sample_rate // 2
                right_offset = 0

            assert(output[0].shape[0] == 1)

            min_len = min([i.shape[2] for i in output])
            output = [i[:,:,:min_len] for i in output]
            output = torch.cat(output, 0)  # torch.Size([sample_rate, C, T])
            output = output.mean(0).numpy()

            if self.postprocess['type'] == 'median': # before restoring full sequence
                smoothed_output = np.zeros_like(output)
                for c in range(output.shape[0]):
                    smoothed_output[c] = median_filter(output[c], size=self.postprocess['value'])
                output = smoothed_output / smoothed_output.sum(0, keepdims=True)

            output = np.argmax(output, 0)

            output = restore_full_sequence(output, 
                full_len=label.shape[-1], 
                left_offset=left_offset, 
                right_offset=right_offset, 
                sample_rate=self.sample_rate
            )

            if self.postprocess['type'] == 'mode': # after restoring full sequence
                output = mode_filter(output, self.postprocess['value'])

            if self.postprocess['type'] == 'purge':

                trans, starts, ends = get_labels_start_end_time(output)
                
                for e in range(0, len(trans)):
                    duration = ends[e] - starts[e]
                    if duration <= self.postprocess['value']:
                        
                        if e == 0:
                            output[starts[e]:ends[e]] = trans[e+1]
                        elif e == len(trans) - 1:
                            output[starts[e]:ends[e]] = trans[e-1]
                        else:
                            mid = starts[e] + duration // 2
                            output[starts[e]:mid] = trans[e-1]
                            output[mid:ends[e]] = trans[e+1]

            label = label.squeeze(0).cpu().numpy()

            assert(output.shape == label.shape)
            
            return video, output, label

    def test(self, test_dataset, mode, device, label_dir, result_dir=None, model_path=None):
        
        assert(test_dataset.mode == 'test')

        self.model.eval()
        self.model.to(device)

        if model_path:
            self.model.load_state_dict(torch.load(model_path))
        
        with torch.no_grad():

            for video_idx in tqdm(range(len(test_dataset))):
                
                video, pred, label = self.test_single_video(
                    video_idx, test_dataset, mode, device, model_path)

                pred = [self.event_list[int(i)] for i in pred]
                
                if not os.path.exists(os.path.join(result_dir, 'prediction')):
                    os.makedirs(os.path.join(result_dir, 'prediction'))

                file_name = os.path.join(result_dir, 'prediction', f'{video}.txt')
                file_ptr = open(file_name, 'w')
                file_ptr.write('### Frame level recognition: ###\n')
                file_ptr.write(' '.join(pred))
                file_ptr.close()

        acc, edit, f1s = func_eval(
            label_dir, os.path.join(result_dir, 'prediction'), test_dataset.video_list)

        result_dict = {
            'Acc': acc,
            'Edit': edit,
            'F1@10': f1s[0],
            'F1@25': f1s[1],
            'F1@50': f1s[2]
        }
        
        return result_dict



class BreakfastTrainer(GTEATrainer):
    def __init__(self, encoder_params, decoder_params, diffusion_params, 
        event_list, sample_rate, temporal_aug, set_sampling_seed, postprocess, device):

        self.device = device
        self.num_classes = len(event_list)
        self.encoder_params = encoder_params
        self.decoder_params = decoder_params
        self.event_list = event_list
        self.sample_rate = sample_rate
        self.temporal_aug = temporal_aug
        self.set_sampling_seed = set_sampling_seed
        self.postprocess = postprocess

        self.model = ASDiffusionModel(encoder_params, decoder_params, diffusion_params, self.num_classes, self.device)
        print('Model Size: ', sum(p.numel() for p in self.model.parameters()))
        assert len(self.model.encoder.encoder.layers)==8 and len(self.model.decoder.module.layers)==diffusion_params['decoder_actual_layers']
        assert all(l.residual_groupwise_ldf is None and l.replacement.__class__.__name__=='BreakfastTemporalGRN' for l in self.model.encoder.encoder.layers)
        assert self.model.sampling_timesteps==25
        print('Actual architecture: Encoder8x256 GRN, L4/6/8; Decoder'+str(len(self.model.decoder.module.layers))+'x128 parallel Mamba+CA K5 '+str([z.dilation for z in self.model.decoder.module.layers])+'; DDIM25',flush=True)

    def train(self, train_train_dataset, train_test_dataset, test_test_dataset, loss_weights, class_weighting, soft_label,
              num_epochs, batch_size, learning_rate, weight_decay, label_dir, result_dir, log_freq, log_train_results=True,
              random_seed=12345):

        device = self.device
        self.model.to(device)

        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        optimizer.zero_grad()

        restore_epoch = -1
        step = 1
        saved_rng_state = None
        saved_health = None
        from ops import IMPLEMENTATION
        monitor = Monitor(result_dir)

        if os.path.exists(result_dir):
            if 'latest.pt' in os.listdir(result_dir):
                if os.path.getsize(os.path.join(result_dir, 'latest.pt')) > 0:
                    saved_state = torch.load(os.path.join(result_dir, 'latest.pt'))
                    if saved_state.get('experiment_identity') != run_identity():raise RuntimeError('Resume source identity mismatch')
                    if saved_state.get('resume_allowed') is not True or saved_state.get('boundary_implementation')!=IMPLEMENTATION or saved_state.get('decoder_class_weight') is not False:raise RuntimeError('Resume numerical/loss identity mismatch')
                    saved_health=saved_state['health_monitor']
                    self.model.load_state_dict(saved_state['model'])
                    optimizer.load_state_dict(saved_state['optimizer'])
                    restore_epoch = saved_state['epoch']
                    step = saved_state['step']
                    saved_rng_state = saved_state.get('rng_state')
                    restore_gradient_state(self.model, saved_state.get('gradient_accumulation'), step, batch_size)
                    if saved_rng_state is None:
                        raise RuntimeError('Refusing non-exact resume: latest.pt has no rng_state')

        if class_weighting:
            class_weights = train_train_dataset.get_class_weights()
            class_weights = torch.from_numpy(class_weights).float().to(device)
            ce_criterion = nn.CrossEntropyLoss(ignore_index=-100, weight=class_weights, reduction='none')
        else:
            ce_criterion = nn.CrossEntropyLoss(ignore_index=-100, reduction='none')

        decoder_ce_criterion=nn.CrossEntropyLoss(ignore_index=-100,reduction='none')
        monitor = Monitor(result_dir,saved_health)
        def snapshot():
            return dict(experiment_identity=run_identity(),model=self.model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,step=step,rng_state=capture_rng_state(generator),gradient_accumulation=capture_gradient_state(self.model,step,batch_size),forensic_current_video_step=step,current_video=video,current_losses={k:float(v.detach()) for k,v in loss_dict.items()})
        bce_criterion = nn.BCELoss(reduction='none')
        mse_criterion = nn.MSELoss(reduction='none')
        
        def seed_worker(worker_id):
            worker_seed = torch.initial_seed() % 2**32
            random.seed(worker_seed)
            np.random.seed(worker_seed)

        generator = torch.Generator()
        generator.manual_seed(random_seed)
        if saved_rng_state is not None:
            restore_rng_state(saved_rng_state, generator)
        train_train_loader = torch.utils.data.DataLoader(
            train_train_dataset, batch_size=1, shuffle=True, num_workers=4,
            worker_init_fn=seed_worker, generator=generator)
        
        if result_dir:
            if not os.path.exists(result_dir):
                os.makedirs(result_dir)
            logger = SummaryWriter(result_dir)
        
        for epoch in range(restore_epoch+1, num_epochs):

            self.model.train()
            epoch_started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            
            epoch_running_loss = 0
            monitor.begin_epoch()
            
            for _, data in enumerate(train_train_loader):

                feature, label, boundary, video = data
                feature, label, boundary = feature.to(device), label.to(device), boundary.to(device)
                
                if _==0:
                    boundary_capture={}
                    boundary_hook=self.model.decoder.register_forward_hook(lambda module,args,output:boundary_capture.update(logits=output))
                loss_dict = self.model.get_training_loss(feature, 
                    event_gt=F.one_hot(label.long(), num_classes=self.num_classes).permute(0, 2, 1),
                    boundary_gt=boundary,
                    encoder_ce_criterion=ce_criterion, 
                    encoder_mse_criterion=mse_criterion,
                    encoder_boundary_criterion=bce_criterion,
                    decoder_ce_criterion=decoder_ce_criterion,
                    decoder_mse_criterion=mse_criterion,
                    decoder_boundary_criterion=bce_criterion,
                    soft_label=soft_label
                )

                if _==0:
                    boundary_hook.remove()
                    bg=torch.autograd.grad(loss_weights['decoder_boundary_loss']*loss_dict['decoder_boundary_loss'],boundary_capture['logits'],retain_graph=True)[0]
                    with (Path(result_dir)/'boundary_gradients.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=epoch,step=step,video=video,weighted_boundary_logits_gradient_norm=float(bg.detach().norm()),scope='one sample; before batch division; not model parameter gradient'))+'\n')
                    del bg,boundary_capture
                # ##############
                # # feature    torch.Size([1, F, T])
                # # label      torch.Size([1, T])
                # # boundary   torch.Size([1, 1, T])
                # # output    torch.Size([1, C, T]) 
                # ##################

                total_loss = 0

                for k,v in loss_dict.items():
                    total_loss += loss_weights[k] * v

                with (Path(result_dir)/'loss_components.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=epoch,step=step,video=video,raw={k:float(v.detach()) for k,v in loss_dict.items()},weighted={k:loss_weights[k]*float(v.detach()) for k,v in loss_dict.items()}))+'\n')

                if result_dir:
                    for k,v in loss_dict.items():
                        logger.add_scalar(f'Train-{k}', loss_weights[k] * v.item() / batch_size, step)
                    logger.add_scalar('Train-Total', total_loss.item() / batch_size, step)

                if not torch.isfinite(total_loss):
                    state=snapshot();state["resume_allowed"]=False;atomic_save(state,Path(result_dir)/"nonfinite_loss.pt")
                    raise FloatingPointError("Nonfinite training loss; stop this experiment")
                total_loss /= batch_size
                total_loss.backward()
                try:
                    extra=torch.stack([gradient_norm(self.model),loss_dict["decoder_ce_loss"].detach()]) if step%batch_size==0 else loss_dict["decoder_ce_loss"].detach().reshape(1)
                    observed=finite_guard(self.model,optimizer,"gradient",extra=extra)
                    monitor.video(observed[-1])
                    if step%batch_size==0:monitor.before_update(self.model,optimizer,epoch,step,observed[0],snapshot)
                    if step%batch_size==0 and observed[0]>=1000:
                        state=snapshot();state.update(resume_allowed=False,reason='finite global gradient >=1000; optimizer update not executed',global_gradient_norm=observed[0]);atomic_save(state,Path(result_dir)/'severe_gradient_before_update.pt')
                        raise FloatingPointError('Severe finite gradient: protective stop before Adam')
                except FloatingPointError:
                    state=snapshot();state["resume_allowed"]=False;atomic_save(state,Path(result_dir)/"gradient_stop.pt");raise
                record_video(self.model, result_dir, epoch, step, video, total_loss)
        
                epoch_running_loss += total_loss.item()
                
                if step % batch_size == 0:
                    optimizer.step()
                    try:finite_guard(self.model,optimizer,"parameter")
                    except FloatingPointError:
                        state=snapshot();state["resume_allowed"]=False;atomic_save(state,Path(result_dir)/"nonfinite_parameter.pt");raise
                    optimizer.zero_grad()
                    record_first_update(self.model, optimizer, result_dir, epoch, step)

                step += 1
                
            epoch_running_loss /= len(train_train_dataset)
            monitor.end_epoch(optimizer,epoch)

            print(f'Epoch {epoch} - Running Loss {epoch_running_loss}')
            record_epoch(result_dir, epoch, epoch_running_loss, epoch_started)
        
            if epoch % log_freq == 0:

                if result_dir:

                    atomic_save(self.model.state_dict(), f'{result_dir}/epoch-{epoch}.model')
        
                # for mode in ['encoder', 'decoder-noagg', 'decoder-agg']:
                for mode in ['decoder-agg']: # Default: decoder-agg. The results of decoder-noagg are similar

                    test_result_dict = self.test(
                        test_test_dataset, mode, device, label_dir,
                        result_dir=os.path.join(result_dir, "predictions", f"epoch-{epoch}"), model_path=None)

                    if result_dir:
                        for k,v in test_result_dict.items():
                            logger.add_scalar(f'Test-{mode}-{k}', v, epoch)

                        np.save(os.path.join(result_dir, 
                            f'test_results_{mode}_epoch{epoch}.npy'), test_result_dict)

                    monitor.evaluation(epoch,test_result_dict)
                    for k,v in test_result_dict.items():
                        print(f'Epoch {epoch} - {mode}-Test-{k} {v}')


                    if log_train_results:

                        train_result_dict = self.test(
                            train_test_dataset, mode, device, label_dir,
                            result_dir=result_dir, model_path=None)

                        if result_dir:
                            for k,v in train_result_dict.items():
                                logger.add_scalar(f'Train-{mode}-{k}', v, epoch)

                            np.save(os.path.join(result_dir, 
                                f'train_results_{mode}_epoch{epoch}.npy'), train_result_dict)
                            
                        for k,v in train_result_dict.items():
                            print(f'Epoch {epoch} - {mode}-Train-{k} {v}')

            # Save every completed epoch, after any evaluation; no pending gradients.
            if result_dir:
                state = {
                    'experiment_identity': run_identity(),
                    'model': self.model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'step': step,
                    'rng_state': capture_rng_state(generator),
                    'gradient_accumulation': capture_gradient_state(self.model, step, batch_size),
                }
                monitor.save_latest(state)

        if result_dir:
            logger.close()


Trainer = {"50salads": SaladsTrainer, "gtea": GTEATrainer, "breakfast": BreakfastTrainer}[DATASET]


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('--config', type=str)
    parser.add_argument('--device', type=int)
    parser.add_argument('--data-root', type=str, default=None)
    args = parser.parse_args()

    all_params = load_config_file(args.config)
    locals().update(all_params)

    print(args.config)
    print(all_params)
    set_random_seed(all_params.get('random_seed', 12345))
    formal_policy()

    if args.device != -1 and 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.device)
    
    data_root = args.data_root or root_data_dir
    feature_dir = os.path.join(data_root, dataset_name, 'features')
    label_dir = os.path.join(data_root, dataset_name, 'groundTruth')
    mapping_file = os.path.join(data_root, dataset_name, 'mapping.txt')

    event_list = np.loadtxt(mapping_file, dtype=str)
    event_list = [i[1] for i in event_list]
    num_classes = len(event_list)

    train_video_list = np.loadtxt(os.path.join(
        data_root, dataset_name, 'splits', f'train.split{split_id}.bundle'), dtype=str)
    test_video_list = np.loadtxt(os.path.join(
        data_root, dataset_name, 'splits', f'test.split{split_id}.bundle'), dtype=str)

    train_video_list = [i.split('.')[0] for i in train_video_list]
    test_video_list = [i.split('.')[0] for i in test_video_list]

    train_data_dict = get_data_dict(
        feature_dir=feature_dir, 
        label_dir=label_dir, 
        video_list=train_video_list, 
        event_list=event_list, 
        sample_rate=sample_rate, 
        temporal_aug=temporal_aug,
        boundary_smooth=boundary_smooth
    )

    test_data_dict = get_data_dict(
        feature_dir=feature_dir, 
        label_dir=label_dir, 
        video_list=test_video_list, 
        event_list=event_list, 
        sample_rate=sample_rate, 
        temporal_aug=temporal_aug,
        boundary_smooth=boundary_smooth
    )
    
    train_train_dataset = VideoFeatureDataset(train_data_dict, num_classes, mode='train')
    train_test_dataset = VideoFeatureDataset(train_data_dict, num_classes, mode='test')
    test_test_dataset = VideoFeatureDataset(test_data_dict, num_classes, mode='test')

    trainer = Trainer(dict(encoder_params), dict(decoder_params), dict(diffusion_params), 
        event_list, sample_rate, temporal_aug, set_sampling_seed, postprocess,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    )    

    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    trainer.train(train_train_dataset, train_test_dataset, test_test_dataset, 
        loss_weights, class_weighting, soft_label,
        num_epochs, batch_size, learning_rate, weight_decay,
        label_dir=label_dir, result_dir=os.path.join(result_dir, naming), 
        log_freq=log_freq, log_train_results=log_train_results,
        random_seed=all_params.get('random_seed', 12345)
    )
