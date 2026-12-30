"""Validate split metadata and create lazy windows to reduce memory use."""
from pathlib import Path
import json, hashlib
import numpy as np
import torch
from torch.utils.data import Dataset
from training.era5_finetuning import era5_config as C

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()

def read_manifest(data_dir=C.DATA_DIR, verify_hashes=True):
    root = Path(data_dir)
    path = root / 'split_metadata.json'
    m = json.loads(path.read_text(encoding='utf-8'))
    if m.get('status') != 'complete' or m.get('experiment_id') != C.EXPERIMENT_ID:
        raise ValueError('Incomplete data or mismatched experiment ID. Check the prepared ERA5 data and split metadata.')
    if m.get('channels') != list(C.CHANNELS) or m.get('selected_source_indices') != [0,900]:
        raise ValueError('Channels or source time range differ from the rebuild configuration.')
    for split, dates in C.SPLIT_RANGES.items():
        s = m['splits'][split]
        if (s['start'],s['end'],s['months']) != (*dates,C.EXPECTED_MONTHS[split]):
            raise ValueError(f'{split} dates or length differ from the configuration.')
        p = root / s['filename']
        if not p.is_file() or (verify_hashes and file_hash(p) != s['sha256']):
            raise ValueError(f'{p} is missing or has a mismatched hash.')
    p = root / 'land_sea_mask.npz'
    if not p.exists() or (verify_hashes and file_hash(p) != m['land_mask_sha256']):
        raise ValueError('Land mask missing or version mismatch.')
    return m, file_hash(path)

def read_mask(data_dir=C.DATA_DIR):
    with np.load(Path(data_dir)/'land_sea_mask.npz', allow_pickle=False) as f:
        mask=np.asarray(f['data']).squeeze()
    if mask.shape != (90,180) or not set(np.unique(mask)).issubset({0,1}) or not np.any(mask==1):
        raise ValueError('Land mask must have shape (90,180), with land=1 and ocean=0.')
    return mask==1

class MonthlyWindows(Dataset):
    def __init__(self, data, months, input_step=12, predict_step=12):
        self.data=data
        self.months=np.asarray(months).astype('datetime64[M]')
        self.input_step=input_step;self.predict_step=predict_step
        if len(data)!=len(months) or len(data)<input_step+predict_step:
            raise ValueError('Month count differs from data length or is insufficient for window construction.')
        if not np.all(np.diff(self.months).astype(int)==1):
            raise ValueError('The monthly time axis contains gaps. Windows require consecutive months.')
    def __len__(self):
        return len(self.data)-self.input_step-self.predict_step+1
    def __getitem__(self,i):
        if i<0 or i>=len(self):raise IndexError(i)
        j=i+self.input_step
        return torch.from_numpy(self.data[i:j]),torch.from_numpy(self.data[j:j+self.predict_step,0:1])
    def target_months(self):
        return np.stack([self.months[i+self.input_step:i+self.input_step+self.predict_step] for i in range(len(self))]).astype('U7')

def load_split(split, data_dir=C.DATA_DIR):
    with np.load(Path(data_dir)/f'{split}_data.npz',allow_pickle=False) as f:
        data=np.asarray(f['data'],dtype=np.float32);months=f['months'].astype('U7')
    expected=np.arange(np.datetime64(C.SPLIT_RANGES[split][0],'M'),np.datetime64(C.SPLIT_RANGES[split][1],'M')+1,dtype='datetime64[M]').astype('U7')
    if data.shape != (C.EXPECTED_MONTHS[split],5,90,180) or not np.array_equal(months,expected):
        raise ValueError(f'{split} shape or dates differ from the configured split.')
    for c in range(5):
        if not np.isfinite(data[:,c]).all():raise ValueError(f'{split} channel {c} contains non-finite values.')
    return MonthlyWindows(data,months,C.INPUT_STEP,C.PREDICT_STEP)
