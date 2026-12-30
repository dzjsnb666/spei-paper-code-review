# SPEI-3 drought prediction code

This local review package contains training and prediction workflows for five deep learning models, prediction-skill evaluation, CMIP6 model selection, integrated gradients (IG), and plotting scripts for the figures listed below. The random forest implementation and upstream climate-factor generation remain under review. Their status is documented in [rf_review_pending/README.md](rf_review_pending/README.md).

## Environment and inputs

Run commands from this repository root. Training requires PyTorch, timm, OpenSTL and a compatible CUDA environment. Analysis and plotting dependencies are listed in [requirements.txt](requirements.txt). Exact dependency versions from the original compute host remain to be confirmed.

Set the environment variable SPEI_DATA_ROOT to your input-data directory. The default is data/ under the repository root. This package reads preprocessed MAT and NPZ inputs. Datasets, checkpoints and intermediate analysis products must be supplied separately. Paths below are relative to the repository root unless prefixed with SPEI_DATA_ROOT.

## SimVP configuration and Supplementary Figure S34

The model factory constructs models/simvp_model.py with its default architecture parameters. Supplementary Figure S34 describes this implementation.

| Component | Configuration |
| --- | --- |
| Input | 12 months x 5 channels x 90 latitudes x 180 longitudes, with batch dimension omitted |
| Channel order | SPEI, soil moisture, SST, snow and sea ice |
| Output | 12 months x 1 SPEI-3 channel x 90 latitudes x 180 longitudes |
| Spatial encoder | Two ConvSC layers, with strides 1 and 2. Both produce 64 channels. Spatial sizes are 90 x 180 and 45 x 90. |
| ConvSC | 3 x 3 Conv2d, GroupNorm with two groups, then SiLU |
| Translator | Six gSTA-based modules at 45 x 90. Fold 12 x 64 into 768 channels. Apply gSTA at 768 channels, project to 256, apply four 256-channel modules, then apply the final 256-channel gSTA and project to 768. Restore 12 x 64. |
| gSTA | Kernel-size argument 21, giving a 5 x 5 depthwise convolution followed by a 7 x 7 depthwise convolution with dilation 3. MixMLP expansion ratio is 8. The configured maximum DropPath rate is 0.1. |
| Temporal mapping | Restore time, permute to channels x time x latitude x longitude, then apply Conv3D with kernel (3,1,1), padding (1,0,0), BatchNorm3d and GELU. |
| Skip path | Features from the first encoder layer at 90 x 180 pass through a separate temporal mapping module. |
| Decoder | Conv2d expands 64 to 256 channels, PixelShuffle x2 restores 64 channels at 90 x 180, then GroupNorm and SiLU. Add the mapped skip features, apply a 64-to-64 ConvSC, then a separate 64-to-1 readout. |
| Loss | Land-area and lead-weighted MAE plus 0.1 times the spatial Fourier discrepancy. Lead weights decrease linearly from 2 to 1. |
| Output clipping | Disabled in the configured experiments |

ConvSC and GASubBlock are provided by the external OpenSTL dependency. The model wrappers in this package define their composition and the two added temporal mapping modules. The legacy identifier SwinST_7var315 refers to the five-input-channel Swin Transformer baseline in this experiment.

## Data inputs, training and prediction

The model workflows expect prepared NPZ arrays with the key data and shape [time, 5, 90, 180]. The five channels are SPEI-3, soil moisture, sea surface temperature, snow and sea ice. The expected inputs are already standardized and detrended as used in the experiments. Dataset paths and filenames are configured in training/training_config.py, training/era5_finetuning/era5_config.py and ig_attribution/ig_config.py.

The ERA5 rebuild workflow additionally validates split_metadata.json, per-file SHA-256 hashes, dates and a land mask. It requires the original prepared training, validation and test files and their corresponding metadata. The CMIP6 and plotting workflows require the NPZ or MAT inputs and checkpoints documented below. Adapting paths or data loaders to a different environment requires checking channel order, grid orientation, temporal splits and normalization against the experimental setup.

The public review package starts from prepared inputs. The upstream preparation and conversion scripts and prepared data are outside this package. Their availability and the source data and processing details need to be settled with the authors and the journal before publication.

- **CMIP6 training and prediction.** Entry points are in training/. Run pretrain_cmip6.py, followed by the relevant finetune_cmip6_*.py and predict_cmip6_*.py scripts for the historical period or SSP scenarios. Model implementations are in models/.
- **ERA5 training and prediction.** In the training directory's era5_finetuning/ subdirectory, run finetune_era5.py followed by predict_era5.py. Configure inputs, checkpoints and outputs in training_config.py and era5_config.py.

## Skill evaluation and CMIP6 model selection

The training directory's evaluate_skill.py reads ERA5 and CMIP6 prediction NPZ files and calculates grid-cell NSE, temporal correlations and ensemble statistics. The plotting directory's select_cmip6_models.py ranks CMIP6 models by agreement with the historical ERA5 NSE spatial pattern. Both require a valid land mask.

The selection score is the arithmetic mean of twelve cosine-latitude-weighted spatial correlations between ERA5 and each CMIP6 model's NSE field. The top ten define the improved SimVP main analysis and are retained across the historical period and all three SSP scenarios. They match the shaded rows in Supplementary Table S1.

The selected models are ACCESS-CM2, ACCESS-ESM1-5, CMCC-CM2-SR5, CMCC-ESM2, EC-Earth3-Veg-LR, GFDL-ESM4, IPSL-CM6A-LR, MIROC6, MPI-ESM1-2-LR and MRI-ESM2-0.

For individual-period correlation fields, combine models in Fisher-z space. For correlation changes, average model-wise future-minus-historical differences. NSE ensembles use arithmetic means. Figure 2 thresholds negative NSE at zero before taking model-wise differences and stipples at 80% directional agreement.

## Main figures and Supplementary Figure S1

All five plotting entries require the grid-aligned mask at era5_processed_dataset/land_sea_mask.npz. Historical predictions are read from results-absolute-cmip6-historical-finetune-detrend/CMIP6_Finetune-12-12/. Future predictions are read from results-absolute-cmip6-ssp-finetune-detrend/. Prediction NPZ files contain preds and targets.

| Figure | Script | Inputs and calculation |
| --- | --- | --- |
| Main Figure 1 | [plot_fig1.py](figure_scripts/plot_fig1.py) | Rebuilt ERA5 predictions at results-absolute-era5-finetune-detrend_rebuild/ERA5_Finetune/SimVP/era5_predictions.npz, historical CMIP6 SimVP predictions, and the nse variable in SPEI_DATA_ROOT/seas5/nse_detrend.mat. Plots historical skill at 1-, 3- and 6-month leads. |
| Main Figure 2 | [plot_fig2.py](figure_scripts/plot_fig2.py) | Paired historical and future SimVP predictions for SSP1-2.6, SSP3-7.0 and SSP5-8.5. Thresholds each model's negative NSE at zero before calculating future-minus-historical changes, ensemble agreement and area statistics. |
| Main Figure 3 | [RF plotting reference implementation](rf_review_pending/plot_fig3.py) | Historical and future SimVP predictions and thirteen factors in SPEI_DATA_ROOT/cmip6/{model}/attribution_factors_{period}.mat. The script that produced the adopted manuscript figure remains to be identified. This entry provides the available reference implementation for review. |
| Main Figure 4 | [plot_fig4.py](figure_scripts/plot_fig4.py) | For each of ssp126, ssp370 and ssp585, reads change_all_mean from SPEI_DATA_ROOT/cmip6/{scenario}_attribution_factors_change_ens_mean.mat and change_consis from {scenario}_attribution_factors_change_consistency.mat in the same directory. Selects lead-3 Niño 3.4 teleconnection, SPEI persistence, aridity and background SPEI variability. The upstream factor-generation version remains under review. |
| Supplementary Figure S1 | [plot_fig_s1.py](figure_scripts/plot_fig_s1.py) | Rebuilt ERA5 era5_predictions.npz files for all five DL models. Rows show models and columns show 1-, 3- and 6-month leads. Values that would display as negative zero are labelled 0.00. |

## Supplementary Figures S34 and S35

| Figure | Implementation in this package | Output status |
| --- | --- | --- |
| S34 | models/simvp_model.py and the model configuration above | Architecture illustration. The editable illustration is maintained with the manuscript assets. |
| S35 | figure_scripts/select_cmip6_models.py | Recomputes selection scores and writes the ranking CSV. The archived bar-chart rendering script is outside this focused package. |

## Random forest and factor products

The reference scripts in rf_review_pending/ cover the statistical workflow associated with Main Figure 3 and Supplementary Figures S19-S20. They require the corresponding SimVP predictions, the thirteen-factor MAT products and the land mask.

The manuscript uses 21 Giorgi regions and describes pooling valid land cells from the ten selected CMIP6 models, a 70/30 training/holdout split, R-squared evaluation and 100 random reshuffles. The reference code uses an 80/20 split, explained variance and five permutation repeats. Its plotting entry uses NSE as the response. Its permutation ranking returns factor order without implementing the manuscript's 100-reshuffle significance calculation. Detailed verification items are recorded in rf_review_pending/README.md.

Main Figure 4 reads precomputed factor MAT products. The plotted SPEI-variance label follows the manuscript. The calculation and units in the formal upstream products remain to be confirmed against their generating script.

## Six IG supplementary figures

All six figures use [plot_ig.py](ig_attribution/plot_ig.py). Each reads one aggregate NPZ from summary/ig/ under the analysis output directory, plus the plotting land mask. Aggregates contain spatial absolute-attribution maps, input-month attributions and variable attribution shares. Figure numbers follow the manuscript after the addition of the SimVP architecture as Supplementary Figure S34.

| Figure | Region, period and lead | Aggregate NPZ |
| --- | --- | --- |
| S21 | Amazonia, historical, 3 months | historical_AMZ_lead3_calendar_drought.npz |
| S22 | Amazonia, SSP5-8.5, 3 months | ssp585_AMZ_lead3_calendar_drought.npz |
| S23 | Alaska, historical, 6 months | historical_ALA_lead6_calendar_drought.npz |
| S24 | Alaska, SSP5-8.5, 6 months | ssp585_ALA_lead6_calendar_drought.npz |
| S36 | Western North America, historical, 6 months | historical_WNA_lead6_calendar_drought.npz |
| S37 | Western North America, SSP5-8.5, 6 months | ssp585_WNA_lead6_calendar_drought.npz |

Existing formal aggregate NPZ files can be plotted directly. Recomputing IG requires preprocessed data and fine-tuned SimVP checkpoints for the ten selected CMIP6 models in the historical period and SSP5-8.5. Configure paths in [ig_config.py](ig_attribution/ig_config.py).

Each region–lead–model combination uses 36 test windows balanced across target calendar months and 32 midpoint integration steps. The baseline matches the twelve input calendar months to the training-period monthly climatology. Where training variability is absent, the baseline equals the actual input. The target is the negative of cosine-latitude-weighted regional mean predicted SPEI-3 over valid target-region land cells.

Absolute IG is summed over the twelve input months and averaged across test windows within each climate model. Sum over valid source cells to obtain five variable masses, normalize them to variable shares within each model, then average shares and maps equally across the ten selected climate models. The source attributions cover both land and ocean. Plot SPEI, soil moisture and snow over land, and SST and sea ice over ocean. Each map uses its own positive-value 99th percentile within that display domain, with intensities below 3% hidden. Compare variables using their numerical shares.

Input-month rows labelled 12 through 1 run from the earliest input month (t-11) to the latest (t). The target option drought selects the sign of the regional prediction. Calendar sampling includes both wet and dry cases. Selecting only observed drought cases requires the separate sample-mode drought option.

The settings file also supports broader period, region and ablation workflows. The commands below specify the six manuscript IG combinations explicitly and run IG alone.

Use a new output directory restricted to the six combinations listed above.

~~~sh
python ig_attribution/compute_ig.py --output-dir ig_attribution/outputs_paper_ig --only-ig --periods historical ssp585 --regions AMZ --leads 3 --ig-samples 36 --ig-steps 32 --sample-mode calendar --target drought
python ig_attribution/compute_ig.py --output-dir ig_attribution/outputs_paper_ig --only-ig --periods historical ssp585 --regions ALA WNA --leads 6 --ig-samples 36 --ig-steps 32 --sample-mode calendar --target drought
python ig_attribution/aggregate_ig.py --output-dir ig_attribution/outputs_paper_ig
python ig_attribution/plot_ig.py --output-dir ig_attribution/outputs_paper_ig
~~~

PNG files are written to figures_publication/ under that output directory. The aggregation script reports coverage against all regions and perturbation analyses. For these commands, verify the six requested IG aggregates.

## Package architecture

~~~text
spei-paper-code-review/
├── figure_scripts/
│   ├── plot_fig1.py
│   ├── plot_fig2.py
│   ├── plot_fig4.py
│   ├── plot_fig_s1.py
│   └── select_cmip6_models.py
├── ig_attribution/
│   ├── aggregate_ig.py
│   ├── check_ig.py
│   ├── compute_ig.py
│   ├── ig_config.py
│   ├── ig_utils.py
│   └── plot_ig.py
├── model_layers/
│   ├── convlstm_cells.py
│   └── predrnn_cells.py
├── model_utils/
│   ├── patch_embed.py
│   └── patch_recovery.py
├── models/
│   ├── convlstm_model.py
│   ├── predrnn_model.py
│   ├── simvp_model.py
│   ├── swinlstm_model.py
│   └── swinst_model.py
├── rf_review_pending/
│   ├── README.md
│   ├── plot_fig3.py
│   └── rf_analysis.py
├── training/
│   ├── era5_finetuning/
│   │   ├── era5_config.py
│   │   ├── era5_data_loader.py
│   │   ├── era5_model_factory.py
│   │   ├── finetune_era5.py
│   │   ├── predict_era5.py
│   │   └── skill_metrics.py
│   ├── data_loader.py
│   ├── evaluate_skill.py
│   ├── finetune_cmip6_future.py
│   ├── finetune_cmip6_history.py
│   ├── model_factory.py
│   ├── predict_cmip6_future.py
│   ├── predict_cmip6_history.py
│   ├── pretrain_cmip6.py
│   └── training_config.py
├── README.md
├── code_manifest.csv
├── experiment_args.py
└── requirements.txt
~~~

The main workflow starts with prepared inputs, followed by CMIP6 pretraining, dataset-specific fine-tuning, prediction, skill evaluation and model selection, followed by figure assembly. IG loads the fine-tuned SimVP checkpoints and preprocessed inputs. The RF reference workflow reads prediction skill and external factor products.

## Verification and provenance

[code_manifest.csv](code_manifest.csv) records source files, review-copy adjustments and SHA-256 hashes. Source-file hashes refer to the original experiment files. Review-copy hashes refer to the files in this package.

Run the synthetic-data IG checks with the following command.

~~~sh
python -B ig_attribution/check_ig.py
~~~

The English-language pass updates comments, docstrings, documentation and runtime messages. Full training and figure reproduction require the original data, checkpoints and compatible runtime. Resolve the items in [rf_review_pending/README.md](rf_review_pending/README.md) before selecting the final release contents.

