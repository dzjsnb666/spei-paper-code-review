# Implementations requiring verification before release

## Main Figure 3 and random forest analysis

The files rf_analysis.py and plot_fig3.py provide the available local reference implementation. The adopted manuscript Figure 3 differs from outputs associated with this implementation. The figure archive identifies a separate rerun as the source of the adopted figure.

The reference implementation uses a 20% holdout set and five permutation repeats. The manuscript describes a 30% holdout set and 100 reshuffles. Identify the script and inputs used for the adopted figure and reconcile the statistical procedure with the methods before choosing the release version.

Further differences concern the score and significance procedure. The reference computes explained_variance_score and uses scoring="explained_variance" for permutation ranking. The manuscript names R-squared. These metrics differ when residuals have a nonzero mean. The ranking function performs five repeats and returns ranked indices. The manuscript's significance calculation using 100 random reshuffles is absent from this reference implementation.

The reference uses 200 trees, max_features="sqrt", min_samples_leaf=5 and random_state=20261103. It clips training-derived factor quantiles at 1% and 99% and imputes missing values from training medians. These are reference-code settings that still require confirmation against the adopted Figure 3 workflow.

The reference plot uses NSE as the response. Its intended manuscript counterparts are Main Figure 3 and Supplementary Figures S19-S20.

## Upstream climate factors for Main Figure 4 and random forest analysis

The Main Figure 4 plotting script reads the formal factor MAT products. The exact version used to generate those products remains unconfirmed.

The manuscript describes temporal variances for background SPEI and VPD. The current supplementary captions for the broader background-factor panels describe temporal standard deviations. Reconcile those descriptions with the formal products as part of the upstream verification.

The original project's calculate_all_attribution_factors_cmip6.m uses nanstd for background SPEI and VPD variability. That unverified MATLAB script is outside this package. Check the provenance and calculation of the formal MAT products before finalizing whether each reported variability measure represents variance or standard deviation.

## Data access, dependencies and redistribution

Provide access details for formal checkpoints and input data, grid masks and the SEAS5 NSE file. Record dependency versions used on the compute host.

Existing third-party attribution notices are retained in the code. Confirm redistribution terms for these components before publication.

