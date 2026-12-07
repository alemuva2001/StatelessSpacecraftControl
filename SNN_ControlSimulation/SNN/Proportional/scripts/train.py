"""TBPTT in chronological order; state carries between chunks, not episodes."""
import argparse
import json
import random
import hashlib
from pathlib import Path
from tqdm import tqdm
try:
    from reporting import plot_history
except ImportError:
    plot_history = None
import numpy as np
import torch
from proportional_data import load_episode, make_split, verify_split, sensor_shape, TARGET_KIND, overfit_scene_split
from proportional_model import ProportionalSNN, device_auto, build_model
from episode_store import EpisodeStore
from torque_objective import objective_weights, amplitude_metrics


@torch.no_grad()
def predict(model,x,device):
    x_dev=x.to(device)
    state=model.initial(device=device)
    values=[]
    for frame in x_dev:
        y,state=model(frame[None],state)
        values.append(y[0])
    return torch.stack(values).cpu()


def save_epoch_checkpoints(checkpoint, out, best, best_mse):
    """Preserve independent objective/MSE winners and the latest finished epoch."""
    out=Path(out)
    def save(name, payload):
        temporary=out/(name+'.tmp')
        torch.save(payload,temporary)
        temporary.replace(out/name)
    score=checkpoint['selection_score']; mse=checkpoint['validation_mse']
    if score<best:
        save('best.pt',dict(checkpoint,checkpoint_kind='best_objective'))
        best=score
    if mse<best_mse:
        save('best_mse.pt',dict(checkpoint,checkpoint_kind='best_mse',
                              selection_metric='normalized_mse',selection_score=mse))
        best_mse=mse
    save('last.pt',dict(checkpoint,checkpoint_kind='last'))
    return best,best_mse


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True); p.add_argument('--out',default=str(Path(__file__).resolve().parents[1]/'outputs'/'first'))
    p.add_argument('--epochs',type=int,default=15); p.add_argument('--chunk',type=int,default=128)
    p.add_argument('--size',type=int,default=64); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='auto'); p.add_argument('--lr',type=float,default=0.002)
    p.add_argument('--lr-scheduler',choices=['plateau','none'],default='plateau')
    p.add_argument('--lr-metric',choices=['mse','objective'],default='mse',help='Validation metric for LR reductions, independent of training loss and checkpoint selection')
    p.add_argument('--lr-patience',type=int,default=5,help='Tolerated epochs without improvement; reduction on the next one')
    p.add_argument('--lr-factor',type=float,default=0.5)
    p.add_argument('--min-lr',type=float,default=1e-6)
    p.add_argument('--cache-mode',choices=['memory','stream'],default='memory',help='stream loads one episode at a time without a full dataset RAM cache')
    p.add_argument('--feature-grid',type=int,default=4,help='Spatial pooling grid before GRU; 4 preserves the baseline')
    p.add_argument('--spatial-reduction',choices=['average','learned'],default='average',help='Fixed average or learned channel-wise spatial reduction, initially equivalent to the average')
    p.add_argument('--encoder-checkpoint',help='Transfer and freeze the NeuralD visual encoder; requires --size 256')
    p.add_argument('--init-checkpoint',help='Fine-tune existing P weights/config, preserving their torque normalization; fresh optimizer')
    p.add_argument('--overfit-scene',type=int,help='Diagnostic: train and replay all 26 directions of one training scene')
    p.add_argument('--overfit-episode',type=int,help='Diagnostic: train and replay one episode; no held-out validation')
    p.add_argument('--loss',choices=['mse','balanced'],default='mse')
    p.add_argument('--torque-threshold',type=float,default=0.1,help='Fraction of training peak separating low/high torque per axis')
    p.add_argument('--low-torque-factor',type=float,default=None,help='Low-bin MSE multiplier; default 1/torque-threshold squared (100 at 0.1)')
    args=p.parse_args()
    if args.overfit_scene is not None and args.overfit_episode is not None:
        p.error("Choose overfit-scene OR overfit-episode")
    diagnostic=args.overfit_scene is not None or args.overfit_episode is not None
    if args.init_checkpoint and args.encoder_checkpoint:
        p.error('Choose init-checkpoint OR encoder-checkpoint')
    initial_ck=None
    if args.init_checkpoint:
        initial_ck=torch.load(args.init_checkpoint,map_location='cpu',weights_only=False)
        if initial_ck.get('target_kind')!=TARGET_KIND: p.error('Initialization checkpoint must target P+gyro')
        if args.size!=initial_ck['config']['size']: p.error('--size must match the initialization checkpoint')
        if args.feature_grid!=4 or args.spatial_reduction!='average':
            p.error('With init-checkpoint, architecture comes from its config; omit spatial overrides')
    if args.encoder_checkpoint and (args.size!=256 or args.spatial_reduction!='average' or args.feature_grid!=4):
        p.error('Transferred NeuralD requires --size 256 and no custom spatial-reduction/feature-grid')
    if args.encoder_checkpoint and not Path(args.encoder_checkpoint).is_file():
        p.error('NeuralD encoder checkpoint does not exist')
    if not 0<args.torque_threshold<1: p.error('torque-threshold must be between zero and one')
    if min(args.epochs,args.chunk,args.size)<1: p.error('epochs/chunk/size must be positive')
    if args.low_torque_factor is None: args.low_torque_factor=1/args.torque_threshold**2
    if not np.isfinite(args.low_torque_factor) or args.low_torque_factor<=0: p.error('low-torque-factor must be finite and positive')
    if args.lr<=0 or not np.isfinite(args.lr): p.error('lr must be finite and positive')
    if args.lr_patience<0: p.error('lr-patience must be nonnegative')
    if not 0<args.lr_factor<1: p.error('lr-factor must be between 0 and 1')
    if not 0<=args.min_lr<=args.lr: p.error('min-lr must be between zero and lr')
    torch.set_num_threads(4); torch.manual_seed(args.seed); random.seed(args.seed)
    device=device_auto() if args.device=='auto' else args.device
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    if any((out/name).exists() for name in ('best.pt','best_mse.pt','last.pt')):
        raise FileExistsError('Use a fresh --out to preserve checkpoints')
    if args.overfit_scene is not None:
        split=overfit_scene_split(args.data,args.overfit_scene)
        print(f'[OVERFIT SCENE {args.overfit_scene}] 26 training episodes replayed; NOT validation',flush=True)
    elif args.overfit_episode is None:
        split=make_split(args.data,args.seed); verify_split(split)
    else:
        name=f'ep_{args.overfit_episode:04d}_states.mat'
        if not (Path(args.data)/name).is_file(): raise FileNotFoundError(name)
        split={'train':[name],'val':[],'test':[]}
        print(f'[OVERFIT MODE] Training and replaying {name}; no generalisation measurement',flush=True)
    replay_names=split['train'] if diagnostic else split['val']
    score_label='Replay' if diagnostic else 'Val'
    (out/'split.json').write_text(json.dumps(split,indent=2))
    print(f'Device: {device}',flush=True)
    print(f'Input size: {args.size}x{args.size}')
    print(f'Batch size: 1 | TBPTT: {args.chunk} steps')
    print(f"Dataset split: {len(split['train'])} train / {len(split['val'])} val / {len(split['test'])} test episodes")
    print(f'Target: P + gyroscopic compensation | Loss: {args.loss}',flush=True)
    if args.loss=='balanced': print(f'Low-torque threshold: {args.torque_threshold:g}; MSE multiplier: {args.low_torque_factor:g}',flush=True)
    cache=EpisodeStore(args.data,args.size,args.cache_mode)
    print(f'Data loading: {args.cache_mode}',flush=True)
    dt=None; reference_kp=None; reference_shape=None
    scale=torch.zeros(3)
    train_names=set(split['train'])
    for name in tqdm([n for names in split.values() for n in names],desc='  Check',unit='episode'):
        x,y,t,kp=cache[name]
        shape=sensor_shape(Path(args.data)/name)
        if dt is None:
            dt=float(np.diff(t)[0]); reference_kp=kp; reference_shape=shape
        if not np.allclose(np.diff(t),dt,atol=1e-8,rtol=1e-6):
            raise ValueError('All episodes must have identical fixed dt')
        if not np.allclose(kp,reference_kp): raise ValueError('Fixed Kp required')
        if shape!=reference_shape: raise ValueError('Fixed sensor shape required')
        if name in train_names: scale=torch.maximum(scale,y.abs().amax(0))
        del x,y
    scale=scale.clamp_min(1e-8)
    encoder_provenance=None
    initialization=None
    if initial_ck is not None:
        if not np.allclose(dt,initial_ck['dt']) or not np.allclose(reference_kp,initial_ck['kp']) or tuple(reference_shape)!=tuple(initial_ck['sensor_shape']):
            raise ValueError('Initialization/data timestep, gains or sensor shape differ')
        old_scale=torch.tensor(initial_ck['scale'],dtype=torch.float32)
        if old_scale.shape!=(3,) or not torch.isfinite(old_scale).all() or not (old_scale>0).all():
            raise ValueError('Invalid normalization in initialization checkpoint')
        print(f'New train peak [Nm]: {scale.tolist()}; preserving checkpoint normalization',flush=True)
        scale=old_scale
        model=build_model(initial_ck['config'])
        model.load_state_dict(initial_ck['model'],strict=True)
        encoder_provenance=initial_ck.get('encoder_provenance')
        initialization=dict(path=str(Path(args.init_checkpoint).resolve()),epoch=initial_ck['epoch'],
            sha256=hashlib.sha256(Path(args.init_checkpoint).read_bytes()).hexdigest(),normalization='preserved',optimizer='fresh')
        print(f'Fine-tuning P checkpoint epoch {initial_ck["epoch"]}; architecture from checkpoint',flush=True)
    elif args.encoder_checkpoint:
        model=build_model(dict(model_type='neurald_transfer',size=args.size))
        encoder_provenance=model.load_derivative_encoder(args.encoder_checkpoint)
        print('Frozen NeuralD visual encoder, 8x8 pooling, 4 internal spike steps; trainable P GRU/head',flush=True)
    else:
        model=ProportionalSNN(size=args.size,feature_grid=args.feature_grid,spatial_reduction=args.spatial_reduction)
        print(f'Spatial reduction: {args.spatial_reduction}',flush=True)
    model=model.to(device)
    opt=torch.optim.Adam([v for v in model.parameters() if v.requires_grad],lr=args.lr)
    scheduler=(torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,mode='min',factor=args.lr_factor,patience=args.lr_patience,
        threshold=0.0,threshold_mode='abs',min_lr=args.min_lr)
        if args.lr_scheduler=='plateau' else None)
    print(f'LR scheduler: {args.lr_scheduler}; metric={args.lr_metric}; patience={args.lr_patience}; factor={args.lr_factor}; min_lr={args.min_lr:g}')
    best=float('inf'); best_mse=float('inf'); history=[]
    print(f'\nNormalisation torque_peak [Nm]: {scale.tolist()}')
    print(f'Model: {sum(v.numel() for v in model.parameters()):,} params')
    print(f'Trainable: {sum(v.numel() for v in model.parameters() if v.requires_grad):,} params')
    print(f'\nStarting training - epochs 1..{args.epochs}')
    print('=' * 60,flush=True)
    for epoch in range(args.epochs):
        model.train(); names=split['train'].copy(); random.shuffle(names)
        total=0.; count=0; train_objective=0.
        progress=tqdm(names,desc='  Train',unit='episode',leave=False)
        for name in progress:
            x,y,_,_=cache[name]
            x_dev=x.to(device); y_dev=(y/scale).to(device)
            weights=objective_weights(y_dev,args.loss,args.torque_threshold,args.low_torque_factor)
            state=model.initial(device=device)
            opt.zero_grad()
            for start in range(0,len(x_dev),args.chunk):
                predictions=[]
                end=min(start+args.chunk,len(x_dev))
                for frame in x_dev[start:end]:
                    pred,state=model(frame[None],state); predictions.append(pred[0])
                pred=torch.stack(predictions)
                loss=(pred-y_dev[start:end]).square().mean()
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
                objective=((pred-y_dev[start:end]).square()*weights[start:end]).sum()
                if not torch.isfinite(objective): raise RuntimeError('Nonfinite objective')
                objective.backward()
                train_objective+=objective.item()
                state=model.detach(state)
                total+=loss.item()*(end-start); count+=end-start
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            progress.set_postfix(loss=f'{total/count:.6f}')
            del x,y,x_dev,y_dev,state,pred,predictions,loss,weights,objective
        model.eval()
        errors=[]; val_objectives=[]; val_preds=[]; val_targets=[]
        for n in tqdm(replay_names,desc=f'  {score_label}',unit='episode',leave=False):
            x,y,_,_=cache[n]
            prediction=predict(model,x,device)
            error=(prediction-y/scale).square()
            errors.append(error)
            val_objectives.append(float((error*objective_weights(y/scale,args.loss,args.torque_threshold,args.low_torque_factor)).sum()))
            val_preds.append(prediction*scale); val_targets.append(y)
            del x,y
        val=torch.cat(errors).mean().item()
        if not np.isfinite(val): raise RuntimeError('Nonfinite validation loss')
        selection_score=float(np.mean(val_objectives)) if args.loss=='balanced' else val
        if not np.isfinite(selection_score): raise RuntimeError('Nonfinite validation objective')
        phase_metrics=amplitude_metrics(torch.cat(val_preds),torch.cat(val_targets),scale,args.torque_threshold)
        lr_used=opt.param_groups[0]['lr']
        scheduler_score=val if args.lr_metric=='mse' else selection_score
        if scheduler is not None: scheduler.step(scheduler_score)
        lr_next=opt.param_groups[0]['lr']
        row=dict(epoch=epoch+1,train_mse=total/count,val_mse=val,lr=lr_used,lr_next=lr_next,train_objective=train_objective/len(names),val_objective=selection_score,val_amplitude_metrics=phase_metrics); history.append(row)
        if lr_next<lr_used:
            print(f'[LR] {score_label} {args.lr_metric} plateau: {lr_used:.2e} -> {lr_next:.2e} for next epoch',flush=True)
        improved=selection_score<best
        flag=f' <- best ({args.loss})' if improved else ''
        print(f"Epoch {epoch+1:03d}/{args.epochs} | Train: {total/count:.6f} | {score_label}: {val:.6f} | LR: {row['lr']:.2e}{flag}",flush=True)
        if args.loss=='balanced':
            print(f"  Balanced objective: Train={row['train_objective']:.6f} | {score_label}={selection_score:.6f}",flush=True)
        print(f"  {score_label} RMSE [Nm] high/low X,Y,Z: "
              f"{[r['rmse_nm'] for r in phase_metrics['high_torque']]} / "
              f"{[r['rmse_nm'] for r in phase_metrics['low_torque']]}",flush=True)
        if diagnostic:
            print(f"  Replay wrong-sign fraction X,Y,Z: {phase_metrics['wrong_sign_high']}",flush=True)
            print(f"  Replay prediction/target RMS X,Y,Z: {phase_metrics['prediction_target_rms_ratio_high']}",flush=True)
        checkpoint=dict(mode='overfit_scene' if args.overfit_scene is not None else 'overfit' if diagnostic else 'held_out',
                        target_kind=TARGET_KIND,model=model.state_dict(),config=model.config,scale=scale.tolist(),
                        dt=dt,sensor_shape=reference_shape,kp=reference_kp.tolist(),split=split,
                        seed=args.seed,epoch=epoch+1,args=vars(args),
                        encoder_provenance=encoder_provenance,
                        initialization=initialization,
                        selection_metric=args.loss,selection_score=selection_score,
                        validation_mse=val,validation_objective=selection_score,
                        evaluation_partition='replay' if diagnostic else 'val',
                        scheduler_state=scheduler.state_dict() if scheduler is not None else None)
        best,best_mse=save_epoch_checkpoints(checkpoint,out,best,best_mse)
        (out/'history.json').write_text(json.dumps(history,indent=2))
        if plot_history is not None:
            plot_history(history,out/'training_history.png',score_label)
    print(f'\nTraining complete. Best {score_label.lower()} {args.loss} objective: {best:.6f}')
    print(f"Best model weights: {out/'best.pt'}")
    print(f"Best MSE weights: {out/'best_mse.pt'} ({best_mse:.6f})")
    print(f"Last epoch weights: {out/'last.pt'}")
    if plot_history is not None:
        print(f"Training curves: {out/'training_history.png'}")

if __name__=='__main__': main()
