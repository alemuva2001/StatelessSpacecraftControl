"""Target-only amplitude balancing; never supplies labels to the model input."""
import math
import torch


def objective_weights(target, mode='mse', threshold=0.1, low_torque_factor=None):
    """Full-episode [T,3] weights; slice these for TBPTT, never renormalise chunks.

    Each axis has equal weight. Each present amplitude bin has equal weight.
    Low-bin MSE is multiplied by low_torque_factor. None preserves 1/threshold**2.
    Bins describe amplitude, not guaranteed physical transient/recovery phases.
    """
    if mode == 'mse':
        return torch.full_like(target,1/target.numel())
    if mode != 'balanced' or not 0 < threshold < 1:
        raise ValueError('Expected mse/balanced and threshold between zero and one')
    factor=1/threshold**2 if low_torque_factor is None else low_torque_factor
    if not math.isfinite(factor) or factor<=0:
        raise ValueError('low_torque_factor must be finite and positive')
    high=target.abs()>threshold
    weights=torch.zeros_like(target)
    counts_high=high.sum(0)
    counts_low=(~high).sum(0)
    groups=(counts_high>0).to(target.dtype)+(counts_low>0).to(target.dtype)
    for mask,counts,multiplier in [(high,counts_high,1.),(~high,counts_low,factor)]:
        weights+=mask.to(target.dtype)*multiplier/(counts.clamp_min(1)*groups*target.shape[1])
    return weights


def amplitude_metrics(pred,target,scale,threshold):
    """Per-axis physical errors and sign counts; None for empty axis bins."""
    result={}
    high=(target/scale).abs()>threshold
    for name,mask in [('high_torque',high),('low_torque',~high)]:
        stats=[]
        for axis in range(3):
            m=mask[:,axis];e=pred[m,axis]-target[m,axis]
            stats.append(dict(n=int(m.sum()),rmse_nm=float(e.square().mean().sqrt()) if len(e) else None,
                              mae_nm=float(e.abs().mean()) if len(e) else None))
        result[name]=stats
    result['wrong_sign_high']=[float(((pred[:,i]*target[:,i]<0)&high[:,i]).sum()/high[:,i].sum())
                               if high[:,i].any() else None for i in range(3)]
    result['prediction_target_rms_ratio_high']=[
        float((pred[high[:,i],i].square().mean()/target[high[:,i],i].square().mean()).sqrt())
        if high[:,i].any() else None for i in range(3)]
    return result
