"""Predict from rebuilt ERA5 checkpoints and save dated NPZ outputs and skill curves."""
from pathlib import Path
import sys,os,gc,csv,json,tempfile,argparse
os.environ.setdefault('USE_LIBUV','0')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from training.era5_finetuning import era5_config as C
from training.era5_finetuning.era5_data_loader import read_manifest, read_mask, load_split, file_hash
from training.era5_finetuning.era5_model_factory import ModelFactor, checked_checkpoint
from training.era5_finetuning.finetune_era5 import make_args
from training.era5_finetuning.skill_metrics import score_lead

def plot_curves(rows,path,labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#173b61','#437b94','#98764d','#657756','#865b76']
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for name,color in zip(labels,colors):
        sub=sorted([r for r in rows if r['model']==name],key=lambda x:x['lead'])
        for ax,key in zip(axes,['correlation_grid_area_mean','nse_grid_area_mean']):
            ax.plot([r['lead'] for r in sub],[r[key] for r in sub],'-o',color=color,label=name,ms=3,lw=1.8)
    for ax,title in zip(axes,['Area-mean temporal correlation','Area-mean grid NSE']):
        ax.set_title(title);ax.set_xlabel('Lead month');ax.set_xticks(range(1,13));ax.grid(alpha=.2);ax.axhline(0,color='black',lw=.6)
    axes[0].legend(fontsize=8)
    fig.suptitle('ERA5 absolute prediction | test block: 1985-2014')
    fig.tight_layout();fig.savefig(path,dpi=300,bbox_inches='tight');plt.close(fig)

def predict_one(name,dataset,mask,latitude,signature):
    cp=C.new_checkpoint(name)
    d=checked_checkpoint(cp,name,signature)
    model=ModelFactor._build_model(make_args(name,1,C.NUM_EPOCHS))
    model.load_state_dict(d['net_param'],strict=True)
    epoch=int(d['epoch']);del d
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=model.to(device).eval()
    out=C.RESULT_ROOT/name;out.mkdir(parents=True,exist_ok=True)
    result_path=out/'era5_predictions.npz'
    if result_path.exists():raise FileExistsError(f'Result already exists. Select a new output path: {result_path}')
    loader=DataLoader(dataset,batch_size=C.BATCH_SIZE[name],shuffle=False,drop_last=False,num_workers=C.NUM_WORKERS,pin_memory=device.type=='cuda')
    shape=(len(dataset),12,1,90,180);rows=[]
    target_months=dataset.target_months()
    metadata={'experiment_id':C.EXPERIMENT_ID,'model':name,'prediction_mode':'absolute','checkpoint':str(cp),
              'checkpoint_sha256':file_hash(cp),'checkpoint_epoch':epoch,'dataset_manifest_sha256':signature,
              'test_block':['1985-01','2014-12'],'input_step':12,'predict_step':12,
              'samples':len(dataset),'correlation_definition':'area_mean_of_grid_temporal_r',
              'nse_definition':'grid_temporal_nse_then_coslat_area_mean_no_zero_clipping'}
    with tempfile.TemporaryDirectory(prefix='_prediction_work_',dir=out) as work:
        pred=np.lib.format.open_memmap(Path(work)/'preds.npy',mode='w+',dtype='float32',shape=shape)
        truth=np.lib.format.open_memmap(Path(work)/'targets.npy',mode='w+',dtype='float32',shape=shape)
        try:
            offset=0
            with torch.inference_mode():
                for x,y in tqdm(loader,desc=f'{name} test'):
                    p=model(x.to(device)).float().cpu().numpy();t=y.numpy()
                    if p.shape!=t.shape or p.shape[1:]!=(12,1,90,180):raise ValueError(f'Prediction and target shapes differ: {p.shape}/{t.shape}')
                    if not np.isfinite(p).all():raise FloatingPointError('Predictions contain NaN or Inf.')
                    pred[offset:offset+len(p)]=p;truth[offset:offset+len(p)]=t;offset+=len(p)
            if offset!=len(dataset):raise RuntimeError('Test samples were omitted.')
            pred.flush();truth.flush()
            del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
            nse_maps=[];r_maps=[]
            for lead in range(12):
                values,nr,rr=score_lead(pred[:,lead,0],truth[:,lead,0],mask,latitude)
                row={'model':name,'lead':lead+1,'target_start':str(target_months[0,lead]),'target_end':str(target_months[-1,lead]),**values}
                rows.append(row);nse_maps.append(nr);r_maps.append(rr)
                print(f'{name} lead={lead+1}: R={values["correlation_grid_area_mean"]:.4f}, NSE={values["nse_grid_area_mean"]:.4f}, {row["target_start"]}—{row["target_end"]}',flush=True)
            values={key:np.array([r[key] for r in rows]) for key in values}
            partial=out/'era5_predictions.npz.partial'
            with partial.open('wb') as f:
                np.savez_compressed(f,preds=pred,targets=truth,
                    correlation=values['correlation_grid_area_mean'],**values,
                    nse_maps=np.stack(nse_maps),correlation_maps=np.stack(r_maps),
                    target_months=target_months,input_last_months=dataset.months[11:11+len(dataset)].astype('U7'),
                    latitude=latitude,land_mask=mask,metadata_json=np.array(json.dumps(metadata,ensure_ascii=False)))
            partial.replace(result_path)
        finally:
            pred._mmap.close();truth._mmap.close()
    with (out/'metrics_by_lead.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'prediction_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    plot_curves(rows,out/'era5_correlation_nse_trend.png',[name])
    print('Saved:',result_path,flush=True)
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=C.MODEL_NAMES,default=list(C.MODEL_NAMES))
    parser.add_argument('--check-only',action='store_true')
    opts=parser.parse_args()
    manifest,signature=read_manifest();mask=read_mask()
    for name in opts.models:
        d=checked_checkpoint(C.new_checkpoint(name),name,signature);del d
    if opts.check_only:
        print('Rebuilt data and corresponding checkpoint checks passed.',flush=True);return
    dataset=load_split('test');latitude=np.array(manifest['latitude'])
    rows=[];failures=[]
    for name in opts.models:
        try:rows.extend(predict_one(name,dataset,mask,latitude,signature))
        except Exception as e:
            import traceback
            traceback.print_exc();failures.append((name,str(e)))
        finally:
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
    if rows:
        with (C.RESULT_ROOT/'five_models_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        plot_curves(rows,C.RESULT_ROOT/'five_models_correlation_nse.png',[n for n in opts.models if any(r['model']==n for r in rows)])
    if failures:raise RuntimeError(f'Prediction incomplete for the following models: {failures}')
    print('Prediction complete:',C.RESULT_ROOT,flush=True)

if __name__=='__main__':main()
