"""Save area means of grid-cell temporal metrics and pooled space-time metrics, retaining negative NSE."""
import numpy as np

def weighted_mean(values,weights):
    ok=np.isfinite(values)&np.isfinite(weights)&(weights>0)
    return float(np.sum(values[ok]*weights[ok])/np.sum(weights[ok])) if ok.any() else np.nan

def score_lead(prediction,target,mask,latitude):
    p=np.asarray(prediction[:,mask],dtype=np.float64);y=np.asarray(target[:,mask],dtype=np.float64)
    if not np.isfinite(p).all() or not np.isfinite(y).all():raise ValueError('Metric inputs contain non-finite values.')
    weights=np.broadcast_to(np.cos(np.deg2rad(latitude))[:,None],mask.shape)[mask]
    dp=p-p.mean(0);dy=y-y.mean(0);vp=np.sum(dp*dp,0);vy=np.sum(dy*dy,0);sse=np.sum((p-y)**2,0)
    r=np.full(vy.shape,np.nan);nse=r.copy();ok=vy>1e-10;good=ok&(vp>1e-10)
    nse[ok]=1-sse[ok]/vy[ok];r[good]=np.sum(dp*dy,0)[good]/np.sqrt(vp[good]*vy[good])
    total=len(p)*weights.sum();pm=np.sum(p*weights)/total;ym=np.sum(y*weights)/total
    tv=np.sum((y-ym)**2*weights);pv=np.sum((p-pm)**2*weights);cov=np.sum((p-pm)*(y-ym)*weights)
    result={'correlation_grid_area_mean':weighted_mean(r,weights),'nse_grid_area_mean':weighted_mean(nse,weights),
            'correlation_pooled_area_weighted':float(cov/np.sqrt(pv*tv)) if pv*tv>0 else np.nan,
            'nse_pooled_area_weighted':float(1-np.sum(sse*weights)/tv) if tv>0 else np.nan,
            'rmse_area_weighted':float(np.sqrt(np.sum(sse*weights)/total)),
            'prediction_target_std_ratio':weighted_mean(np.sqrt(vp/np.maximum(vy,1e-20)),weights)}
    nr=np.full(mask.shape,np.nan,dtype=np.float32);rr=nr.copy();nr[mask]=nse;rr[mask]=r
    return result,nr,rr
