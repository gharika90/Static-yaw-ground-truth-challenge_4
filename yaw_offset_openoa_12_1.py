# =============================================================================
# Static Yaw Offset Identification — OST Research Wind Turbine
# WeDoWind Open Data Challenge 4
#
# Author        : Harika Gurram
# Participant   : 12
# Submission    : 1  (OpenOA cosine-fit method)
# Output file   : Results_12_1.csv
#
# Method:
#   Replicates the standard OpenOA static yaw misalignment approach.
#   For each test segment:
#     1. Filter to operational below-rated rows
#     2. Bin normalised power by wind vane angle (1.5 deg bins)
#     3. Fit symmetric cosine: P(v) = A * |cos(v - peak)|^p
#     4. Misalignment = peak angle - mean vane angle
#     5. Snap continuous estimate to nearest class in {0, 4, 6}
#
#   Known limitation: nacelle anemometer bias causes this method to return
#   ~9-10 deg misalignment for all three yaw classes, making them
#   indistinguishable. This is confirmed in the literature and by the
#   challenge results. Submitted as the baseline comparison method.
#
# Reference:
#   OpenOA documentation: https://openoa.readthedocs.io
# =============================================================================

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 0.  CONFIG
# =============================================================================

TRAIN_PATH      = r"train.parquet"
TEST_PATH       = r"test.parquet"
OUTPUT_DIR      = r"."

PARTICIPANT_ID  = "12"
SUBMISSION_NUM  = 1

# Operational filter
VALID_STATUS    = [9.0, 10.0, 13.0]
PITCH_THRESH    = 16.0
MIN_POWER_KW    = 0.1
WS_LO           = 3.0       # OpenOA uses wider window than physics method
WS_HI           = 8.0
YAW_CLASSES     = [0, 4, 6]

# Binning parameters (matching OpenOA defaults)
VANE_BIN_WIDTH  = 1.5       # degrees
WS_BINS         = [(4, 5), (5, 6), (6, 7), (7, 8)]   # wind speed bins
MIN_BIN_COUNT   = 5         # minimum points per vane bin to use in fit
MIN_OP_ROWS     = 30        # minimum operational rows per segment

print("=" * 65)
print("Static Yaw Offset Identification — OST Turbine")
print("Method: OpenOA symmetric cosine fit (Submission 1)")
print("=" * 65)

# =============================================================================
# 1.  LOAD DATA
# =============================================================================
print("\n[1] Loading data...")
train = pd.read_parquet(TRAIN_PATH)
test  = pd.read_parquet(TEST_PATH)
print(f"    Train : {len(train):>10,} rows")
print(f"    Test  : {len(test):>10,} rows  |  {test['segment_id'].nunique()} segments")

# =============================================================================
# 2.  OPERATIONAL FILTER
# =============================================================================

def filter_op(df, lo=WS_LO, hi=WS_HI):
    """Keep operational below-rated rows only."""
    return df[
        df['turbine_status'].isin(VALID_STATUS) &
        (df['power_output']    >  MIN_POWER_KW)  &
        (df['blade_pitch_deg'] <= PITCH_THRESH)   &
        (df['wind_speed']      >= lo)             &
        (df['wind_speed']      <= hi)
    ].copy()

# =============================================================================
# 3.  COSINE FIT FUNCTION (OpenOA standard)
# =============================================================================

def sym_cosine(v, A, p, offset):
    """
    Symmetric cosine curve — standard OpenOA model.
    P(v) = A * |cos(v - offset)|^p
    """
    return A * np.abs(np.cos(np.radians(v - offset))) ** p


def fit_cosine_per_bin(df_op):
    """
    Fit OpenOA cosine curve to operational data.

    Steps:
      1. Normalise power by 95th percentile
      2. Bin by vane angle (1.5 deg bins)
      3. Compute mean normalised power per vane bin
      4. Fit symmetric cosine curve
      5. Return peak angle and mean vane angle

    Returns misalignment estimate (degrees) or NaN if fit fails.
    """
    if len(df_op) < MIN_OP_ROWS:
        return np.nan

    df_op = df_op.copy()

    # Normalise power
    rated = df_op['power_output'].quantile(0.95)
    if rated <= 0:
        return np.nan
    df_op['norm_power'] = df_op['power_output'] / rated

    # Bin vane angles
    vane_edges  = np.arange(-30, 31, VANE_BIN_WIDTH)
    vane_mids   = vane_edges[:-1] + VANE_BIN_WIDTH / 2
    df_op['vb'] = pd.cut(
        df_op['relative_wind_direction'],
        bins=vane_edges,
        labels=vane_mids
    )

    # Mean normalised power per vane bin
    binned = df_op.groupby('vb', observed=True).agg(
        pm=('norm_power', 'mean'),
        n=('norm_power', 'count')
    ).reset_index()
    binned = binned[binned['n'] >= MIN_BIN_COUNT].dropna()
    binned['vb'] = binned['vb'].astype(float)

    if len(binned) < 5:
        return np.nan

    mean_vane = df_op['relative_wind_direction'].mean()

    # Fit symmetric cosine
    try:
        popt, _ = curve_fit(
            sym_cosine,
            binned['vb'].values,
            binned['pm'].values,
            p0=[binned['pm'].max(), 2.0, mean_vane],
            bounds=([0.4, 0.5, -25], [1.3, 15, 15]),
            maxfev=8000
        )
        peak_angle = popt[2]
        misalignment = peak_angle - mean_vane
        return misalignment
    except Exception:
        return np.nan


# =============================================================================
# 4.  ESTIMATE MISALIGNMENT PER TEST SEGMENT
# =============================================================================
print("\n[2] Estimating yaw misalignment per test segment...")

def snap_to_class(value):
    """Snap continuous estimate to nearest class in {0, 4, 6}."""
    if np.isnan(value):
        return 0.0
    return float(min(YAW_CLASSES, key=lambda y: abs(y - value)))


test_results = []
seg_ids = test['segment_id'].unique()

for i, seg_id in enumerate(seg_ids):
    seg    = test[test['segment_id'] == seg_id].copy()
    op_seg = filter_op(seg)

    # Compute misalignment across all ws bins and average
    mis_estimates = []
    for ws_lo, ws_hi in WS_BINS:
        ws_sub = op_seg[
            (op_seg['wind_speed'] >= ws_lo) &
            (op_seg['wind_speed'] <  ws_hi)
        ]
        mis = fit_cosine_per_bin(ws_sub)
        if not np.isnan(mis):
            mis_estimates.append(mis)

    # Fall back: fit on all operational rows combined if per-bin fails
    if len(mis_estimates) == 0:
        mis_overall = fit_cosine_per_bin(op_seg)
        if not np.isnan(mis_overall):
            mis_estimates.append(mis_overall)

    # Average across bins, snap to class
    if len(mis_estimates) > 0:
        final_mis   = np.mean(mis_estimates)
        prediction  = snap_to_class(final_mis)
    else:
        final_mis   = np.nan
        prediction  = 0.0   # default: predict yaw=0 if no data

    test_results.append({
        'segment_id'   : seg_id,
        'misalignment' : final_mis,
        'prediction'   : prediction
    })

    if (i + 1) % 50 == 0:
        print(f"    Processed {i+1}/{len(seg_ids)} segments...")

results_df = pd.DataFrame(test_results)
print(f"\n    Segments processed  : {len(results_df)}")
print(f"    Mean misalignment   : {results_df['misalignment'].mean():.2f}°")
print(f"    Std  misalignment   : {results_df['misalignment'].std():.2f}°")
print(f"    Segments with NaN   : {results_df['misalignment'].isna().sum()}")

# =============================================================================
# 5.  BUILD SUBMISSION FILE
# =============================================================================
print("\n[3] Building submission file...")

seg_map = dict(zip(results_df['segment_id'], results_df['prediction']))
test['yaw_pred'] = test['segment_id'].map(seg_map)

sub = test[['row_id', 'yaw_pred']].copy()
sub.columns = ['row_id', 'yaw_offset']
sub['yaw_offset'] = sub['yaw_offset'].astype(float)

# Validation checks
assert sub['yaw_offset'].isnull().sum() == 0,  "NULL values in yaw_offset"
assert len(sub) == len(test),                   "Row count mismatch"
assert set(sub['yaw_offset'].unique()).issubset({0.0, 4.0, 6.0}), "Invalid class values"

csv_path = f"{OUTPUT_DIR}/Results_{PARTICIPANT_ID}_{SUBMISSION_NUM}.csv"
sub.to_csv(csv_path, index=False)
print(f"    Saved: {csv_path}  ({len(sub):,} rows)")

# =============================================================================
# 6.  SUMMARY
# =============================================================================
print("\n" + "=" * 65)
print("COMPLETE  [OpenOA cosine fit — Submission 1]")
print("=" * 65)
print(f"  Output file   : {csv_path}")
print(f"  Total rows    : {len(sub):,}")
print()
print("  Predicted class distribution:")
print(sub['yaw_offset'].value_counts().sort_index().to_string())
print()
print("  Note on expected performance:")
print("  The nacelle anemometer bias causes this method to return")
print("  ~9-10 deg misalignment for all three yaw classes.")
print("  The cosine peak location barely shifts between classes,")
print("  making discrimination unreliable. This submission serves")
print("  as the standard-method baseline for comparison.")
print("=" * 65)
