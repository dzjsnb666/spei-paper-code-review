"""Fine-tune five ERA5 models from the existing CMIP6 pretrained checkpoints."""
from pathlib import Path
import sys,os,gc,json,csv,random,argparse
os.environ.setdefault('USE_LIBUV','0')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from types import SimpleNamespace
from training.era5_finetuning import era5_config as C
from training.era5_finetuning.era5_data_loader import read_manifest, read_mask, load_split, file_hash
from training.era5_finetuning.era5_model_factory import ModelFactor, checked_checkpoint
from training.training_config import configure_common_args

def seed_everything():
    random.seed(C.RANDOM_SEED);np.random.seed(C.RANDOM_SEED);torch.manual_seed(C.RANDOM_SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(C.RANDOM_SEED)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def make_args(name,steps,epochs):
    args=configure_common_args(SimpleNamespace())
    args.model_name=name;args.batch_size=C.BATCH_SIZE[name]
    args.n_iter_per_epoch=steps;args.num_epochs=epochs;args.num_warmup_epochs=C.WARMUP_EPOCHS
    args.learning_rate=C.FINETUNE_LR;args.min_learning_rate=C.MIN_LR
    args.weight_decay=C.WEIGHT_DECAY;args.fft_loss_weight=C.FFT_LOSS_WEIGHT
    args.model_save_dir=str(C.CHECKPOINT_ROOT/name);args.checkpoint_dir=args.model_save_dir
    args.land_sea_mask_path=str(C.DATA_DIR/'land_sea_mask.npz')
    return args

def train_one(name,train_set,valid_set,mask_np,dataset_sha,epochs):
    seed_everything()
    cp=C.pretrain_checkpoint(name)
    if not cp.is_file():raise FileNotFoundError(cp)
    # Validate pretrained model type and prediction semantics before creating outputs.
    d=checked_checkpoint(cp,name);del d
    out=C.CHECKPOINT_ROOT/name
    if out.exists() and (any(out.glob('*.ckpt')) or (out/'train_logs.csv').exists()):
        raise FileExistsError(f'{out} already contains run files. Choose a new output directory to retain provenance.')
    out.mkdir(parents=True,exist_ok=True)
    pretrain_sha=file_hash(cp)
    (out/'run_config.json').write_text(json.dumps({'experiment_id':C.EXPERIMENT_ID,'model':name,'data_dir':str(C.DATA_DIR),
         'dataset_manifest_sha256':dataset_sha,'pretrain':str(cp),'pretrain_sha256':pretrain_sha,
         'epochs':epochs,'learning_rate':C.FINETUNE_LR,'batch_size':C.BATCH_SIZE[name],
         'split_ranges':C.SPLIT_RANGES,'train_windows':len(train_set),'valid_windows':len(valid_set),
         'seed':C.RANDOM_SEED},ensure_ascii=False,indent=2),encoding='utf-8')
    train_loader=DataLoader(train_set,batch_size=C.BATCH_SIZE[name],shuffle=True,drop_last=True,num_workers=C.NUM_WORKERS,pin_memory=torch.cuda.is_available())
    valid_loader=DataLoader(valid_set,batch_size=C.BATCH_SIZE[name],shuffle=False,drop_last=False,num_workers=C.NUM_WORKERS,pin_memory=torch.cuda.is_available())
    factory=ModelFactor(make_args(name,len(train_loader),epochs))
    factory.load_pretrain_checked(cp)
    mask=torch.from_numpy(mask_np).view(1,1,1,90,180).to(factory.device)
    best=float('inf');early=0
    with (out/'train_logs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['epoch','train_loss','valid_loss','learning_rate','train_samples','valid_samples','best'])
        for epoch in range(epochs):
            tsum=0.;tn=0;vsum=0.;vn=0
            for x,y in tqdm(train_loader,desc=f'{name} epoch {epoch} train'):
                _,loss=factory.train(x,y,mask=mask)
                if not np.isfinite(loss):raise FloatingPointError('Non-finite training loss.')
                tsum+=loss*len(x);tn+=len(x)
            for x,y in tqdm(valid_loader,desc=f'{name} epoch {epoch} valid'):
                _,loss=factory.valid(x,y,mask=mask)
                if not np.isfinite(loss):raise FloatingPointError('Non-finite validation loss.')
                vsum+=loss*len(x);vn+=len(x)
            if tn==0 or vn!=len(valid_set):raise RuntimeError('Training is empty or the final validation batch was omitted.')
            train_loss=tsum/tn;valid_loss=vsum/vn
            improved=valid_loss<best
            if improved:
                best=valid_loss;early=0
                factory.save_rebuild_checkpoint(C.new_checkpoint(name),epoch,dataset_sha,cp,pretrain_sha,valid_loss)
            else:early+=1
            # Aggregate cached batch losses by sample count, then clear the cache.
            factory.train_stf_loss.clear();factory.valid_loss.clear()
            writer.writerow([epoch,train_loss,valid_loss,factory.optimizer.param_groups[0]['lr'],tn,vn,int(improved)]);f.flush()
            print(f'{name} epoch={epoch}, train={train_loss:.6f}, valid={valid_loss:.6f}, best={best:.6f}',flush=True)
            if early>=C.PATIENCE:
                print(f'Early stopping for {name}. Checkpoint: {C.new_checkpoint(name)}',flush=True);break
    del factory

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=C.MODEL_NAMES,default=list(C.MODEL_NAMES))
    parser.add_argument('--epochs',type=int,default=C.NUM_EPOCHS)
    parser.add_argument('--check-only',action='store_true')
    opts=parser.parse_args()
    if opts.epochs<1:raise ValueError('epochs must be greater than zero.')
    _,signature=read_manifest()
    mask=read_mask()
    for name in opts.models:
        cp=C.pretrain_checkpoint(name)
        if not cp.is_file():raise FileNotFoundError(cp)
        d=checked_checkpoint(cp,name);del d
    if opts.check_only:
        print('Data and pretrained checkpoint checks passed.',flush=True);return
    train=load_split('train');valid=load_split('valid')
    print('Training/validation windows:',len(train),len(valid),'Independent test data are excluded from training.',flush=True)
    failures=[]
    for name in opts.models:
        try:train_one(name,train,valid,mask,signature,opts.epochs)
        except Exception as e:
            import traceback
            traceback.print_exc();failures.append((name,str(e)))
        finally:
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
    if failures:raise RuntimeError(f'Fine-tuning incomplete for the following models: {failures}')
    print('Fine-tuning complete for all selected models:',C.CHECKPOINT_ROOT,flush=True)

if __name__=='__main__':main()
