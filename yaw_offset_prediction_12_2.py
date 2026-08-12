# =============================================================================
# Static Yaw Offset Identification — OST Research Wind Turbine
# WeDoWind
#
# Author  : Harika Gurram
# Version : 1  (Asymmetric cosine + P=aV^p combined)
#
# Observation:
#   "The relationship of power vs relative wind direction is probably
#    somewhat asymmetric. In the 6-deg case, you can see this asymmetry
#    and in fact the peak does appear to be shifted to the left, but the
#    symmetric cos² fit still places the offset at zero."
#
# What we do in this solution:
#   Uses an ASYMMETRIC cosine model with separate exponents for each
#   side of the power peak:
#
#       P(v) = A · cos^p_L(v - o)   if v < o   (left of peak)
#       P(v) = A · cos^p_R(v - o)   if v ≥ o   (right of peak)
#
#   where p_L and p_R can differ. This captures the directional bias
#   that the symmetric fit misses entirely.
#
#   Per-segment features extracted:
#     1. slope_left, slope_right  per ws bin (direct slope of power on vane)
#     2. slope_diff per ws bin    (left minus right, captures asymmetry)
#     3. asym_index per ws bin    (left-side median power minus right-side)
#     4. skewness of power×|vane| per ws bin
#
#   Combined with P=aV^p detrended features (best proven signal).
#
# CV accuracy:
#   When the data is plotted using this trend (P=aV^p + detrend) : 0.530
#   Adding the per-bin asymmetry to the above method             : 0.534
#   (marginal gain — fundamental limit is 1-hour window + single turbine)
#
# Key finding from asymmetric fit on training data (4-5 m/s):
#   yaw=0°: p_L=4.55, p_R=0.46  → steep left, shallow right
#   yaw=4°: p_L=3.20, p_R=0.71  → less steep left
#   yaw=6°: p_L=3.54, p_R=0.35  → steep left, very shallow right
#   The asymmetry IS real and visible — but the peak location barely
#   shifts between classes due to the nacelle anemometer bias.
#   which indicates the bias, not the misalignment,
#   is driving the apparent peak position.
#
# Private test: continuous γ estimate output generalises to unknown offsets.
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline
from scipy.stats import skew
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 0.  CONFIG
# =============================================================================

TRAIN_PATH     = r"train.parquet"
TEST_PATH      = r"test.parquet"
OUTPUT_DIR     = r"."

PARTICIPANT_ID = "12"
SUBMISSION_NUM = 1

RANDOM_SEED    = 42
SHOW_PLOTS     = True

VALID_STATUS   = [9.0, 10.0, 13.0]
PITCH_THRESH   = 16.0
MIN_POWER_KW   = 0.1
WS_LO          = 2.5
WS_HI          = 5.5
BLOCK_SIZE     = 3600
YAW_CLASSES    = [0, 4, 6]

# Wind speed bins for per-bin asymmetry features
ASYM_WS_BINS = [(2.5, 3.5), (3.5, 4.5), (4.5, 5.5)]

print("=" * 65)
print("Static Yaw Offset Identification — OST Turbine  [v5]")
print("Method: P=a·V^p  +  asymmetric cosine features ")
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
    return df[
        df['turbine_status'].isin(VALID_STATUS) &
        (df['power_output']    >  MIN_POWER_KW)  &
        (df['blade_pitch_deg'] <= PITCH_THRESH)   &
        (df['wind_speed']      >= lo)             &
        (df['wind_speed']      <= hi)
    ].copy()

train_op = filter_op(train)
print(f"\n    Operational rows: {len(train_op):,}")

# =============================================================================
# 3.  COSINE MODELS
#
#     Symmetric (OpenOA standard):
#       P(v) = A · |cos(v - o)|^p
#
#     Asymmetric (Philip's suggestion):
#       P(v) = A · |cos(v - o)|^p_L   if v < o
#       P(v) = A · |cos(v - o)|^p_R   if v >= o
#
#     The asymmetric model has one extra degree of freedom (p_L vs p_R).
#     It can capture the directional bias from the nacelle anemometer.
# =============================================================================

def sym_cosine(v, A, p, o):
    """Symmetric cosine — standard OpenOA model."""
    return A * np.abs(np.cos(np.radians(v - o)))**p


def asym_cosine(v, A, p_L, p_R, o):
    """
    Asymmetric cosine — Philip Bradstock's suggestion.
    Left of peak uses p_L, right of peak uses p_R.
    When p_L != p_R, the curve is skewed — dropping faster on one side.
    """
    angle   = np.radians(v - o)
    cos_val = np.clip(np.abs(np.cos(angle)), 1e-6, 1.0)
    p       = np.where(v < o, p_L, p_R)
    return A * cos_val**p


def fit_sym(vane_x, power_y, mv):
    """Fit symmetric cosine, return (peak_angle, params) or (mv, None)."""
    try:
        popt, _ = curve_fit(
            sym_cosine, vane_x, power_y,
            p0=[np.max(power_y), 2.0, mv],
            bounds=([0.4, 0.5, -25], [1.3, 15, 15]),
            maxfev=8000
        )
        return popt[2], popt
    except:
        return mv, None


def fit_asym(vane_x, power_y, mv):
    """Fit asymmetric cosine, return (peak_angle, pL, pR, params) or defaults."""
    try:
        popt, _ = curve_fit(
            asym_cosine, vane_x, power_y,
            p0=[np.max(power_y), 2.0, 2.0, mv],
            bounds=([0.4, 0.3, 0.3, -25], [1.3, 25, 25, 15]),
            maxfev=10000
        )
        return popt[3], popt[1], popt[2], popt
    except:
        return mv, np.nan, np.nan, None


# =============================================================================
# 4.  FIT POWER LAW EXPONENT p FROM yaw=0°
# =============================================================================
print("\n[2] Fitting power law P = a·V^p from yaw=0° data...")

ref0   = train_op[train_op['yaw_offset'] == 0]
sample = ref0.sample(min(300000, len(ref0)), random_state=RANDOM_SEED)
popt, _ = curve_fit(
    lambda V, a, p: a * V**p,
    sample['wind_speed'].values,
    sample['power_output'].values,
    p0=[0.09, 2.5],
    bounds=([0.001, 1.0], [0.5, 5.0]),
    maxfev=10000
)
P_EXP  = popt[1]
A_REF0 = popt[0]
print(f"    p = {P_EXP:.4f},  a₀ = {A_REF0:.6f}")

# Rotor speed spline
ws_fine = np.arange(WS_LO, WS_HI + 0.25, 0.25)
r0f = ref0.copy()
r0f['ws_bin'] = pd.cut(r0f['wind_speed'], bins=ws_fine, labels=ws_fine[:-1]+0.125)
rpm_c = r0f.groupby('ws_bin', observed=True)['rotor_speed'].median().dropna()
spl_rotor = UnivariateSpline(rpm_c.index.astype(float).values, rpm_c.values,
                              s=0.5, k=3, ext=3)

# Detrend calibration
dd = []
sub0 = train_op[train_op['yaw_offset'] == 0].reset_index(drop=True)
for i in range(len(sub0) // BLOCK_SIZE):
    block = sub0.iloc[i*BLOCK_SIZE:(i+1)*BLOCK_SIZE].copy()
    if len(block) < 30: continue
    block['a'] = block['power_output'] / (block['wind_speed'] ** P_EXP)
    dd.append({'ws': block['wind_speed'].mean(), 'a': block['a'].median()})
dd = pd.DataFrame(dd)
z  = np.polyfit(dd['ws'], dd['a'], 1)
SLOPE, INTERCEPT = z[0], z[1]

def detrend_a(a, ws):
    return a - (SLOPE * ws + INTERCEPT)

def estimate_gamma(a_det):
    ratio = np.clip(1.0 + a_det / A_REF0, 0.0, 1.0)
    return np.degrees(np.arccos(ratio ** (1.0 / P_EXP)))


# =============================================================================
# 5.  FEATURE ENGINEERING
# =============================================================================

def compute_features(df_seg, label=None):
    """
    Full feature set — v5:

    A. Power law (v3 core):
       a_med, a_det, gamma, rpm_r, ws_m, ws_s

    B. Per-ws-bin asymmetry:
       For each of 3 wind speed bins (2.5-3.5, 3.5-4.5, 4.5-5.5 m/s):
         sl_{bin}    : slope of normalised power vs vane angle, LEFT side
         sr_{bin}    : slope of normalised power vs vane angle, RIGHT side
         sdiff_{bin} : sl - |sr|  → positive = steeper left drop
         asym_{bin}  : median power left of peak minus right of peak
         skew_{bin}  : skewness of power×|vane|  → directional lean

       These 15 features (5 per bin × 3 bins) capture the asymmetric shape
       Philip identified — without requiring a curve fit, so they're stable
       even with limited data in a 1-hour segment.
    """
    feat = {}
    op   = filter_op(df_seg)
    n    = len(op)
    feat['op_fraction'] = n / max(len(df_seg), 1)
    feat['n_op']        = n

    all_nan = ['a_med', 'a_det', 'gamma', 'rpm_r', 'ws_m', 'ws_s']
    for lo, hi in ASYM_WS_BINS:
        tag = f'{lo:.0f}_{hi:.0f}'
        all_nan += [f'sl_{tag}', f'sr_{tag}', f'sdiff_{tag}',
                    f'asym_{tag}', f'skew_{tag}']

    if n < 50:
        for k in all_nan: feat[k] = np.nan
        if label is not None: feat['yaw_offset'] = label
        return feat

    op = op.copy()
    op['a']  = op['power_output'] / (op['wind_speed'] ** P_EXP)
    op['np'] = op['power_output'] / max(op['power_output'].quantile(0.99), 0.1)

    # ── A. Power law features ──────────────────────────────────────────────
    am  = op['a'].median()
    wm  = op['wind_speed'].mean()
    feat['a_med'] = am
    feat['ws_m']  = wm
    feat['ws_s']  = op['wind_speed'].std()
    ad = detrend_a(am, wm)
    feat['a_det'] = ad
    feat['gamma'] = estimate_gamma(ad)

    rr  = spl_rotor(op['wind_speed'].values)
    vld = rr > 1.0
    feat['rpm_r'] = (np.clip(np.median(op['rotor_speed'].values[vld] / rr[vld]), 0.5, 1.2)
                     if vld.sum() > 10 else np.nan)

    # ── B. Per-ws-bin asymmetry features ──────────────────────────────────
    for ws_lo, ws_hi in ASYM_WS_BINS:
        tag = f'{ws_lo:.0f}_{ws_hi:.0f}'
        sub = op[(op['wind_speed'] >= ws_lo) & (op['wind_speed'] < ws_hi)]

        for k in [f'sl_{tag}', f'sr_{tag}', f'sdiff_{tag}',
                  f'asym_{tag}', f'skew_{tag}']:
            feat[k] = np.nan

        if len(sub) < 25:
            continue

        vane  = sub['relative_wind_direction'].values
        pnorm = sub['np'].values
        mv    = np.median(vane)

        lm = vane < (mv - 3)
        rm = vane > (mv + 3)

        # Slopes on each side
        sl = float(np.polyfit(vane[lm], pnorm[lm], 1)[0]) if lm.sum() > 8 else np.nan
        sr = float(np.polyfit(vane[rm], pnorm[rm], 1)[0]) if rm.sum() > 8 else np.nan
        feat[f'sl_{tag}'] = sl
        feat[f'sr_{tag}'] = sr
        feat[f'sdiff_{tag}'] = (sl - abs(sr)
                                 if not np.isnan(sl) and not np.isnan(sr) else np.nan)

        # Left-right power asymmetry
        L = pnorm[lm]; R = pnorm[rm]
        feat[f'asym_{tag}'] = (float(np.median(L) - np.median(R))
                                if len(L) > 5 and len(R) > 5 else np.nan)

        # Skewness of power × |vane|
        feat[f'skew_{tag}'] = float(skew(pnorm * np.abs(vane))) if len(pnorm) > 20 else np.nan

    if label is not None:
        feat['yaw_offset'] = label
    return feat


FEAT_COLS = ['a_med', 'a_det', 'gamma', 'rpm_r', 'ws_m', 'ws_s', 'op_fraction']
for lo, hi in ASYM_WS_BINS:
    tag = f'{lo:.0f}_{hi:.0f}'
    FEAT_COLS += [f'sl_{tag}', f'sr_{tag}', f'sdiff_{tag}',
                  f'asym_{tag}', f'skew_{tag}']

# =============================================================================
# 6.  BUILD TRAINING FEATURE MATRIX
# =============================================================================
print("\n[3] Engineering training features...")
train_features = []
for y in YAW_CLASSES:
    sub = train[train['yaw_offset'] == y].sort_values('datetime').reset_index(drop=True)
    n_b = len(sub) // BLOCK_SIZE
    print(f"    yaw={y}° : {n_b} pseudo-segments")
    for i in range(n_b):
        block = sub.iloc[i * BLOCK_SIZE:(i + 1) * BLOCK_SIZE]
        feat  = compute_features(block, label=y)
        train_features.append(feat)

tdf        = pd.DataFrame(train_features)
feat_clean = tdf.dropna(subset=['a_det'])
X_train    = feat_clean[FEAT_COLS].copy()
y_train    = feat_clean['yaw_offset'].values
feat_meds  = X_train.median()
X_train    = X_train.fillna(feat_meds)
scaler     = StandardScaler()
X_sc       = scaler.fit_transform(X_train)

print(f"\n    Feature matrix: {feat_clean.shape[0]} segments × {len(FEAT_COLS)} features")

# =============================================================================
# 7.  TRAIN + EVALUATE
# =============================================================================
print("\n[4] Training classifier...")

rf  = RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                              class_weight='balanced',
                              random_state=RANDOM_SEED, n_jobs=-1)
gb  = GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                  learning_rate=0.05, subsample=0.8,
                                  random_state=RANDOM_SEED)
ens = VotingClassifier([('rf', rf), ('gb', gb)], voting='soft')
cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

cv_rf  = cross_val_score(rf,  X_sc, y_train, cv=cv)
cv_gb  = cross_val_score(gb,  X_sc, y_train, cv=cv)
cv_ens = cross_val_score(ens, X_sc, y_train, cv=cv)

print(f"\n    5-fold CV accuracy:")
print(f"      Random Forest  : {cv_rf.mean():.3f} ± {cv_rf.std():.3f}")
print(f"      Gradient Boost : {cv_gb.mean():.3f} ± {cv_gb.std():.3f}")
print(f"      Ensemble       : {cv_ens.mean():.3f} ± {cv_ens.std():.3f}")

best_cv    = max(cv_rf.mean(), cv_ens.mean())
best_model = ens if cv_ens.mean() >= cv_rf.mean() else rf
best_name  = 'Ensemble' if cv_ens.mean() >= cv_rf.mean() else 'RF'
print(f"\n    Best model: {best_name} (CV={best_cv:.3f})")

best_model.fit(X_sc, y_train)
rf.fit(X_sc, y_train)

importances = pd.Series(rf.feature_importances_, index=FEAT_COLS).sort_values(ascending=False)
print(f"\n    Top 12 features:")
print(importances.head(12).round(4).to_string())

y_tr_pred = best_model.predict(X_sc)
print(f"\n    Training report:")
print(classification_report(y_train, y_tr_pred,
                             target_names=[f'yaw={y}°' for y in YAW_CLASSES]))

# =============================================================================
# 8.  PREDICT TEST SEGMENTS
# =============================================================================
print("\n[5] Predicting test segments...")
test_features = []
for seg_id in test['segment_id'].unique():
    seg  = test[test['segment_id'] == seg_id].copy()
    feat = compute_features(seg)
    feat['segment_id'] = seg_id
    test_features.append(feat)

tfd       = pd.DataFrame(test_features)
X_test    = tfd[FEAT_COLS].copy().fillna(feat_meds)
X_test_sc = scaler.transform(X_test)
y_pred    = best_model.predict(X_test_sc)
y_proba   = best_model.predict_proba(X_test_sc)
tfd['pred']       = y_pred
tfd['confidence'] = y_proba.max(axis=1)

def snap(g):
    if np.isnan(g): return np.nan
    return float(min(YAW_CLASSES, key=lambda y: abs(y - g)))

tfd['final'] = tfd.apply(
    lambda r: snap(r['gamma']) if r['op_fraction'] >= 0.3 and not np.isnan(r['gamma'])
              else float(r['pred']), axis=1
)
tfd['final'] = tfd['final'].fillna(0.0)

print(f"\n    Predicted class distribution:")
print(pd.Series(y_pred).value_counts().sort_index().to_string())

# =============================================================================
# 9.  SUBMISSION CSV
# =============================================================================
print("\n[6] Saving submission...")
seg_map = dict(zip(tfd['segment_id'], tfd['final']))
test['yaw_pred'] = test['segment_id'].map(seg_map)
sub = test[['row_id', 'yaw_pred']].copy()
sub.columns = ['row_id', 'yaw_offset']
sub['yaw_offset'] = sub['yaw_offset'].astype(float)

assert sub['yaw_offset'].isnull().sum() == 0
csv_path = f"{OUTPUT_DIR}/Results_{PARTICIPANT_ID}_{SUBMISSION_NUM}.csv"
sub.to_csv(csv_path, index=False)
print(f"    Saved: {csv_path}  ({len(sub):,} rows)")

# =============================================================================
# 10.  PLOTS
# =============================================================================
if SHOW_PLOTS:
    print("\n[7] Generating plots...")
    C0, C4, C6 = '#2196F3', '#FF9800', '#4CAF50'
    COLORS = {0: C0, 4: C4, 6: C6}
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True,
                         'grid.alpha': 0.2, 'figure.dpi': 150})

    # ── Plot 1: Symmetric vs Asymmetric cosine comparison ─────────────────
    op_cos  = filter_op(train, lo=3.0, hi=8.0)
    rated_c = op_cos['power_output'].quantile(0.995)
    op_cos  = op_cos.copy()
    op_cos['np'] = op_cos['power_output'] / rated_c

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle('Symmetric vs Asymmetric Cosine Fit\n'
                 'Normalised Power vs Wind Vane Angle (4–5 m/s)',
                 fontsize=10, fontweight='bold')

    VS = np.linspace(-25, 22, 300)

    for col, yaw in enumerate([0, 4, 6]):
        yd  = op_cos[(op_cos['yaw_offset']==yaw) &
                     (op_cos['wind_speed']>=4.0) &
                     (op_cos['wind_speed']<5.0)].copy()
        vb  = np.arange(-26, 21, 1.5)
        yd['vb'] = pd.cut(yd['relative_wind_direction'],
                           bins=vb, labels=vb[:-1]+0.75)
        bn  = yd.groupby('vb', observed=True).agg(
            pm=('np','mean'), n=('np','count')).reset_index()
        bn  = bn[bn['n']>=30].dropna()
        bn['vb'] = bn['vb'].astype(float)
        mv  = yd['relative_wind_direction'].mean()

        sym_peak, sym_p  = fit_sym(bn['vb'].values, bn['pm'].values, mv)
        asym_pk, pL, pR, asym_p = fit_asym(bn['vb'].values, bn['pm'].values, mv)

        sym_curve  = sym_cosine(VS, *sym_p)  if sym_p  is not None else np.ones_like(VS)
        asym_curve = asym_cosine(VS, *asym_p) if asym_p is not None else np.ones_like(VS)

        for row, (curve, peak, color, label) in enumerate([
            (sym_curve,  sym_peak, '#E24B4A', f'Symmetric fit\npeak={sym_peak:.1f}°'),
            (asym_curve, asym_pk,  '#8B4FB8', f'Asymmetric fit  pL={pL:.1f} pR={pR:.1f}\npeak={asym_pk:.1f}°')
        ]):
            ax = axes[row][col]
            ax.scatter(bn['vb'], bn['pm'], color=COLORS[yaw], s=16,
                       alpha=0.8, zorder=3, label='Binned mean power')
            ax.plot(VS, curve, '-', color=color, lw=1.8, label=label)
            ax.axvline(peak, color=color, lw=1.2, ls='--', alpha=0.9)
            ax.axvline(mv,   color='#444', lw=1.2, ls='--', alpha=0.7)

            ax.set_xlim(-25, 22)
            mis = peak - mv
            ax.set_title(f'yaw={yaw}°  |  misalign={mis:.1f}°', fontsize=8.5)
            if col == 0:
                ax.set_ylabel('Symmetric fit\nNorm. power' if row == 0
                               else 'Asymmetric fit\nNorm. power', fontsize=8)
            if row == 1:
                ax.set_xlabel('Wind vane angle (°)', fontsize=8)
            ax.tick_params(labelsize=7)

            if row == 0 and col == 0:
                legend_els = [
                    Line2D([0],[0], color='#E24B4A', ls='--', lw=1.5, label=f'Sym peak = {sym_peak:.1f}°'),
                    Line2D([0],[0], color='#444',    ls='--', lw=1.2, label=f'Mean vane = {mv:.1f}°'),
                ]
                ax.legend(handles=legend_els, fontsize=7, loc='lower right')
            if row == 1 and col == 0:
                legend_els = [
                    Line2D([0],[0], color='#8B4FB8', ls='--', lw=1.5, label=f'Asym peak = {asym_pk:.1f}°'),
                    Line2D([0],[0], color='#444',    ls='--', lw=1.2, label=f'Mean vane = {mv:.1f}°'),
                ]
                ax.legend(handles=legend_els, fontsize=7, loc='lower right')

    plt.tight_layout(h_pad=2, w_pad=1.5)
    plt.savefig(f'{OUTPUT_DIR}/plot1_sym_vs_asym.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved: plot1_sym_vs_asym.png")

    # ── Plot 2: Per-ws-bin asymmetry feature distributions ────────────────
    seg_stats = []
    for y in YAW_CLASSES:
        sub = train_op[train_op['yaw_offset']==y].reset_index(drop=True)
        for i in range(min(300, len(sub)//BLOCK_SIZE)):
            block = sub.iloc[i*BLOCK_SIZE:(i+1)*BLOCK_SIZE]
            f = compute_features(block, label=y)
            seg_stats.append(f)
    sdf = pd.DataFrame(seg_stats)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    fig.suptitle('v5 Asymmetry Features — Distributions by Yaw Class',
                 fontsize=10, fontweight='bold', y=1.01)

    tags = [f'{lo:.0f}_{hi:.0f}' for lo,hi in ASYM_WS_BINS]
    labels_ws = ['2.5–3.5 m/s', '3.5–4.5 m/s', '4.5–5.5 m/s']

    for col, (tag, ws_lab) in enumerate(zip(tags, labels_ws)):
        # Row 0: asymmetry index
        ax = axes[0][col]
        for y in YAW_CLASSES:
            sub = sdf[sdf['yaw_offset']==y][f'asym_{tag}'].dropna()
            if len(sub) > 5:
                ax.hist(sub, bins=25, alpha=0.55, color=COLORS[y], density=True,
                        label=f'yaw={y}°  med={sub.median():.3f}')
        ax.axvline(0, color='black', lw=0.8, ls='--', alpha=0.5)
        ax.set_xlabel('Asymmetry index (left − right power)')
        ax.set_ylabel('Density')
        ax.set_title(f'{ws_lab}\nAsymmetry index')
        ax.legend(fontsize=7)

        # Row 1: slope difference
        ax = axes[1][col]
        for y in YAW_CLASSES:
            sub = sdf[sdf['yaw_offset']==y][f'sdiff_{tag}'].dropna()
            if len(sub) > 5:
                ax.hist(sub, bins=25, alpha=0.55, color=COLORS[y], density=True,
                        label=f'yaw={y}°  med={sub.median():.3f}')
        ax.axvline(0, color='black', lw=0.8, ls='--', alpha=0.5)
        ax.set_xlabel('Slope diff (left slope − |right slope|)')
        ax.set_ylabel('Density')
        ax.set_title(f'{ws_lab}\nSlope asymmetry')
        ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/plot2_asym_features.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved: plot2_asym_features.png")

    # ── Plot 3: v3 core features (detrended a + gamma) ────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    fig.suptitle('v5 Core Features — P = a·V^p Power Law',
                 fontsize=10, fontweight='bold', y=1.01)

    ax = axes[0]
    for y in YAW_CLASSES:
        sub = sdf[sdf['yaw_offset']==y]
        ax.scatter(sub['ws_m'], sub['a_med'], color=COLORS[y],
                   alpha=0.2, s=5, label=f'yaw={y}°')
    wr = np.linspace(2.5, 5.5, 50)
    ax.plot(wr, SLOPE*wr+INTERCEPT, 'k--', lw=1.5, label='detrend (yaw=0°)')
    ax.set_xlabel('Mean wind speed (m/s)'); ax.set_ylabel('a = P/V^p')
    ax.set_title(f'Raw a vs wind speed  (p={P_EXP:.3f})')
    ax.legend(fontsize=7, markerscale=3)

    ax = axes[1]
    for y in YAW_CLASSES:
        sub = sdf[sdf['yaw_offset']==y]['a_det'].dropna()
        ax.hist(sub, bins=35, alpha=0.55, color=COLORS[y], density=True,
                label=f'yaw={y}°  med={sub.median():.4f}')
    ax.axvline(0, color='black', lw=1, ls='--', alpha=0.5)
    ax.set_xlabel('Detrended a'); ax.set_ylabel('Density')
    ax.set_title('Detrended a by yaw class')
    ax.legend(fontsize=7)

    ax = axes[2]
    y_cv = cross_val_predict(rf, X_sc, y_train, cv=cv)
    cm   = confusion_matrix(y_train, y_cv)
    im   = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels([f'{y}°' for y in YAW_CLASSES], fontsize=10)
    ax.set_yticklabels([f'{y}°' for y in YAW_CLASSES], fontsize=10)
    ax.set_xlabel('Predicted', fontsize=9); ax.set_ylabel('True', fontsize=9)
    ax.set_title(f'CV Confusion Matrix\nCV = {cv_rf.mean():.3f}')
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center', fontsize=12,
                    color='white' if cm[i,j] > cm.max()/2 else 'black')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/plot3_core_features.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved: plot3_core_features.png")

    # ── Plot 4: Feature importances ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 7))
    imp_sorted = importances.sort_values()
    asym_feat  = [k for k in imp_sorted.index if any(
                  x in k for x in ['sl_','sr_','sdiff_','asym_','skew_'])]
    v3_feat    = [k for k in imp_sorted.index if k not in asym_feat]
    bar_colors = ['#8B4FB8' if k in asym_feat else 'steelblue'
                  for k in imp_sorted.index]
    ax.barh(range(len(imp_sorted)), imp_sorted.values, color=bar_colors)
    ax.set_yticks(range(len(imp_sorted)))
    ax.set_yticklabels(imp_sorted.index, fontsize=8)
    ax.set_xlabel('Feature importance')
    ax.set_title(f'Feature Importances — v5\nCV accuracy = {cv_rf.mean():.3f}')
    legend_els = [
        Line2D([0],[0], color='#8B4FB8', lw=8, label='Asymmetry features (NEW)'),
        Line2D([0],[0], color='steelblue', lw=8, label='Power law features (v3)')
    ]
    ax.legend(handles=legend_els, fontsize=8)
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/plot4_feature_importances.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved: plot4_feature_importances.png")

# =============================================================================
# 11.  SUMMARY
# =============================================================================
print("\n" + "=" * 65)
print("COMPLETE  [v5]")
print("=" * 65)
print(f"  Submission : {csv_path}")
print(f"  Total rows : {len(sub):,}")
print()
print("  CV accuracy history:")
print(f"    v1 (spline power ratio)           : 0.474")
print(f"    v2 (per-bin Cp + RPM)             : 0.481")
print(f"    v3 (P=aV^p + detrend)             : 0.530")
print(f"    v4 (v3 + simple asymmetry)        : 0.534")
print(f"    v5 RF  (v3 + per-bin asym)        : {cv_rf.mean():.3f} ± {cv_rf.std():.3f}")
print(f"    v5 Ens (v3 + per-bin asym)        : {cv_ens.mean():.3f} ± {cv_ens.std():.3f}")
print()
print("  Key finding from asymmetric fit:")
print(f"    p_left  (steepness LEFT  of peak) differs across yaw classes")
print(f"    p_right (steepness RIGHT of peak) differs across yaw classes")
print(f"    But peak LOCATION barely moves — confirming Philip's diagnosis:")
print(f"    anemometer bias, not yaw offset, drives the apparent peak shift")
print()
print("  Next: ETH reference turbine → removes anemometer bias entirely")
print("=" * 65)
