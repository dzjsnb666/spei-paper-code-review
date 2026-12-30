"""Small synthetic checks; no data files, checkpoint, or GPU required."""

import numpy as np

from ig_utils import baseline_window, box_mask, grid_skill_fields, intervene, monthly_climatology, sample_indices, weighted_grid_skill, weighted_region_skill


def main():
    train = np.zeros((36, 5, 90, 180), dtype=np.float32)
    for t in range(36):
        month = (2 + t) % 12  # First train sample is March.
        train[t] = month + 0.1 * (t // 12)
    clim, support = monthly_climatology(train, 3)
    assert np.isclose(clim[0, 0, 0, 0], 0.1)
    assert np.isclose(baseline_window(clim, 0, 3)[0, 0, 0, 0], 2.1)
    assert support.all()
    ids = sample_indices(337, 3, 24, 123)
    assert len(ids) == 24 and len(set(ids)) == 24
    months = (ids + 3 - 1) % 12
    assert np.array_equal(np.bincount(months, minlength=12), np.full(12, 2))
    short_ids = sample_indices(337, 3, 8, 123)
    short_months = (short_ids + 3 - 1) % 12
    assert len(np.unique(short_months)) == 8
    assert not np.array_equal(np.sort(short_months), np.arange(8))
    assert box_mask("SST_Nino34").any()
    assert box_mask("SST_IOD").any()
    x = np.ones((1, 12, 5, 90, 180), dtype=np.float32)
    b = np.zeros_like(x)
    z = intervene(x, b, "SPEI_recent2", support)
    assert np.all(z[0, :10, 0] == 1) and np.all(z[0, 10:, 0] == 0)
    assert np.all(z[0, :, 1:] == 1)
    z = intervene(x, b, "SST_Nino34", support)
    assert np.all(z[0, :, 2, box_mask("SST_Nino34")] == 0)
    assert np.all(z[0, :, 2, ~box_mask("SST_Nino34")] == 1)
    y = np.zeros((12, 90, 180), dtype=np.float32)
    y[:, 10, 20] = np.arange(12)
    weights = np.zeros((90, 180), dtype=np.float32)
    weights[10, 20] = 1
    perfect = weighted_grid_skill(y, y, weights)
    assert np.isclose(perfect.nse, 1) and np.isclose(perfect.pearson_r, 1)
    fields = grid_skill_fields(y, y)
    assert weighted_region_skill(fields, weights) == perfect
    biased = weighted_grid_skill(y + 1, y, weights)
    assert biased.nse < perfect.nse and np.isclose(biased.pearson_r, 1)
    print("PASS: climatology calendar, sampling, interventions, NSE and Pearson r")


if __name__ == "__main__":
    main()
