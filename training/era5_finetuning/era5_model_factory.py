"""Reuse the five absolute-prediction architectures and loss with checkpoint provenance validation."""
import torch
from training.era5_finetuning import era5_config as C
from training.model_factory import ModelFactor as OriginalFactory

def checked_checkpoint(path, model_name, dataset_sha256=None):
    d = torch.load(path, map_location='cpu', weights_only=True)
    expected = {'model_name':model_name, 'prediction_mode':'absolute', 'input_step':12, 'predict_step':12, 'surface_channels':5}
    for key, value in expected.items():
        if d.get(key) != value:
            raise ValueError(f'{path}: {key}={d.get(key)!r}, required {value!r}.')
    if dataset_sha256 is not None:
        if d.get('experiment_id') != C.EXPERIMENT_ID or d.get('dataset_manifest_sha256') != dataset_sha256:
            raise ValueError('Fine-tuned checkpoint provenance does not match the rebuilt ERA5 data split.')
    if 'net_param' not in d:
        raise ValueError('Checkpoint is missing net_param.')
    return d

class ModelFactor(OriginalFactory):
    def _loss(self, prediction, target, mask=None):
        if mask is None:
            raise ValueError('A valid land mask is required for this experiment.')
        if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
            raise FloatingPointError('Predictions or targets contain NaN or Inf.')
        return super()._loss(prediction, target, mask)

    def load_pretrain_checked(self, path):
        d=checked_checkpoint(path,self.args.model_name)
        self.model.load_state_dict(d['net_param'],strict=True)
        print(f'Pretrained checkpoint: {path}, epoch={d["epoch"]}',flush=True)

    def save_rebuild_checkpoint(self,path,epoch,dataset_sha256,pretrain_path,pretrain_sha256,valid_loss):
        torch.save({'net_param':self.model.state_dict(),'epoch':int(epoch),'model_name':self.args.model_name,
                    'prediction_mode':'absolute','input_step':12,'predict_step':12,'surface_channels':5,
                    'experiment_id':C.EXPERIMENT_ID,'dataset_manifest_sha256':dataset_sha256,
                    'split_ranges':C.SPLIT_RANGES,'pretrain_path':str(pretrain_path),
                    'pretrain_sha256':pretrain_sha256,'valid_loss':float(valid_loss),
                    'validation_reduction':'sample_weighted_batch_means'},path)
