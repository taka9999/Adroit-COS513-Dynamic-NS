import os
# Disable GPflow shape checks
os.environ['GPFLOW_CHECK_SHAPES'] = '0'
os.environ['CHECK_SHAPES'] = 'False'

import random
import numpy as np
import pandas as pd
import tensorflow as tf
tf.config.set_visible_devices([], device_type='GPU')
import gpflow
from gpflow.optimizers import Scipy
from gpflow.utilities import parameter_dict
from scipy.interpolate import CubicSpline

# =============================================================================
# 1. Configuration
# =============================================================================
SEED = 513
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
tf.config.experimental.enable_op_determinism()

# File paths
WD = os.path.dirname(os.path.abspath(__file__)) + '/'
INPUT_YIELDS      = WD + 'daily_smith_wilson_20000101_.csv'
INPUT_PORTFOLIO  = WD + 'sample_portfolio.csv'
OUTPUT_RISK       = WD + 'DGP_1-month_risk_v2.1.csv'
SCENARIO_OUT      = WD + 'DGP_IR_scenarios_1-month_v2.1.csv'
DYNAMIC_PARAMS_OUT = WD + 'dgp_dynamic_params_1-month_v2.1.npz'

# Static initial training period
STATIC_START = '2000-01-01'
STATIC_END   = '2007-12-28'

# Dynamic backtest settings
CAL_END            = '2024-12-31'
WINDOW_SIZE        = 156    # weeks
FORECAST_HORIZON   = 4    # weeks ahead
PRED_TIME          = 1.0 + FORECAST_HORIZON/(WINDOW_SIZE-1)

# Update frequencies
BATCH_UPDATE_FREQ    = 156   # windows
ONLINE_UPDATE_STEPS  = 50    # Adam steps per window
#INDUCING_UPDATE_FREQ = 12   # windows

# # of inducing points
NUM_INDUCING = 40

# Scenario & risk parameters
N_SIM            = 3000
QUANTILE_LEVEL   = 0.05
SCENARIO_SAVING  = 52

# =============================================================================
# 2. Data Loading & Preprocessing
# =============================================================================
# Maturities
MATURITIES  = ['1','5','7','10','15','20','25','30','40']
MATURITIES_F = np.array([float(m) for m in MATURITIES])
NUM_TASKS    = len(MATURITIES)

# Read and resample yields
df_raw = pd.read_csv(INPUT_YIELDS, parse_dates=['Date'])
for m in MATURITIES:
    df_raw[m] = pd.to_numeric(df_raw[m], errors='coerce') * 100.0
df_resampled = (
    df_raw.set_index('Date')
          .resample('W-FRI').last()
          .ffill()
)
# Calibration window [STATIC_START, CAL_END]
calib = df_resampled.loc[STATIC_START:CAL_END]
dates = calib.index
NUM_WINDOWS = len(dates) - WINDOW_SIZE - FORECAST_HORIZON + 1

# Long-format builder
def build_long_format(Y):
    X_list, Y_list = [], []
    win, tasks = Y.shape
    for t in range(win):
        time_norm = t/(win-1) if win>1 else 0.0
        for j in range(tasks):
            X_list.append([time_norm, MATURITIES_F[j], j])
            Y_list.append(Y[t,j])
    return np.array(X_list), np.array(Y_list).reshape(-1,1)

# =============================================================================
# 3. Kernel & SVGP Model Setup
# =============================================================================
def make_kernel():
    k_time = (
        gpflow.kernels.RBF(1, active_dims=[0]) +
        gpflow.kernels.Linear(1, active_dims=[0]) +
        gpflow.kernels.RationalQuadratic(1, active_dims=[0])
    )
    k_mat = (
        gpflow.kernels.RBF(1, active_dims=[1]) +
        gpflow.kernels.Linear(1, active_dims=[1]) +
        gpflow.kernels.Matern32(1, active_dims=[1]) +
        gpflow.kernels.RationalQuadratic(1, active_dims=[1])
    )
    base = k_time + k_mat + k_time * k_mat
    coreg = gpflow.kernels.Coregion(output_dim=NUM_TASKS, rank=1, active_dims=[2])
    return base * coreg

kernel = make_kernel()

Z0 = tf.convert_to_tensor(np.zeros((NUM_INDUCING,3)), dtype=tf.float64)
model = gpflow.models.SVGP(
    kernel, gpflow.likelihoods.Gaussian(), Z0,
    num_latent_gps=1, whiten=True
)
#gpflow.utilities.set_trainable(model.inducing_variable, False)
adam = tf.optimizers.Adam(1e-4)

# =============================================================================
# 4. Static Initial Training
# =============================================================================
static_Y = calib.loc[STATIC_START:STATIC_END][MATURITIES].values
Xs, Ys = build_long_format(static_Y)
# Ensure memory alignment
Xs = np.ascontiguousarray(Xs)
Ys = np.ascontiguousarray(Ys)
Xs_tf = tf.convert_to_tensor(Xs, dtype=tf.float64)
Ys_tf = tf.convert_to_tensor(Ys, dtype=tf.float64)
# Inducing points from static window
perm = np.random.permutation(len(Xs))[:NUM_INDUCING]
model.inducing_variable.Z.assign(Xs[perm])
# Batch optimize static
Scipy().minimize(
    model.training_loss_closure((Xs_tf, Ys_tf)),
    model.trainable_variables,
    options=dict(maxiter=500)
)
print('>> Static initialization done.')

# =============================================================================
# 5. Load Portfolio Cashflows
# =============================================================================
port_df = pd.read_csv(INPUT_PORTFOLIO)
years = 50
n_ports = port_df.filter(like='A').shape[1]
assets = np.vstack([port_df[f'A{i+1}'].values[:years] for i in range(n_ports)])
liabs  = np.vstack([port_df[f'L{i+1}'].values[:years] for i in range(n_ports)])

# =============================================================================
# 6. Dynamic Backtest Loop
# =============================================================================
risk_results = []
all_scenarios = []
# Determine dynamic start index (static end date)
static_end_idx = dates.get_loc(pd.to_datetime(STATIC_END))
dynamic_start = static_end_idx - WINDOW_SIZE + 1 if static_end_idx>=WINDOW_SIZE-1 else 0
scipy_opt = Scipy()
for w in range(dynamic_start, NUM_WINDOWS):
    start = dates[w]
    end   = dates[w+WINDOW_SIZE-1]
    test  = dates[w+WINDOW_SIZE]
    print(f"Window {w-dynamic_start+1}/{NUM_WINDOWS-dynamic_start}: {start.date()}~{end.date()} -> Test {test.date()}")

    # Build window data
    Yw = calib.loc[start:end][MATURITIES].values
    Xw, Yw_vec = build_long_format(Yw)
    Xw_tf = tf.convert_to_tensor(Xw, dtype=tf.float64)
    Yw_tf = tf.convert_to_tensor(Yw_vec, dtype=tf.float64)

    # Periodic batch re-training
    if (w-dynamic_start+1) % BATCH_UPDATE_FREQ == 0:
        Scipy().minimize(
            model.training_loss_closure((Xw_tf, Yw_tf)),
            model.trainable_variables,
            options=dict(maxiter=400)
        )
        print('  >> Batch update applied')

    # Online Adam updates
    for _ in range(ONLINE_UPDATE_STEPS):
        with tf.GradientTape() as tape:
            loss = model.training_loss((Xw_tf, Yw_tf))
        grads = tape.gradient(loss, model.trainable_variables)
        adam.apply_gradients(zip(grads, model.trainable_variables))
        
        # --- Hybrid L‑BFGS refinement（Adam の後に 20 iter）---
    scipy_opt.minimize(
        model.training_loss_closure((Xw_tf, Yw_tf)),
        model.trainable_variables,
        options=dict(maxiter=20)
    )
    #print('  >> Hybrid L-BFGS refinement applied')

    # Inducing point refresh
    #if (w-dynamic_start+1) % INDUCING_UPDATE_FREQ == 0:
    #    perm = np.random.permutation(len(Xw))[:NUM_INDUCING]
    #    model.inducing_variable.Z.assign(Xw[perm])
    #    print('  >> Inducing points refreshed')

    # Prediction & scenario generation
    Xtest = np.array([[PRED_TIME, m, j] for j,m in enumerate(MATURITIES_F)], dtype=np.float64)
    Xtest_tf = tf.convert_to_tensor(Xtest, dtype=tf.float64)
    fmean_tf, fcov_tf = model.predict_f(Xtest_tf, full_cov=True)
    fmean = fmean_tf.numpy().flatten()
    cov2d = fcov_tf.numpy()
    if cov2d.ndim == 3:
        cov2d = cov2d[0]
    cov2d = 0.5*(cov2d + cov2d.T)
    eigvals, eigvecs = np.linalg.eigh(cov2d)
    cov_psd = (eigvecs * eigvals) @ eigvecs.T
    sims = np.random.multivariate_normal(fmean, cov_psd, size=N_SIM)

    # Interpolation to annual cashflows & include mean
    sims_cs = np.vstack([
        CubicSpline(MATURITIES_F, row, bc_type='natural')(np.arange(1,years+1))
        for row in sims
    ]) / 100.0
    mean_cs = CubicSpline(MATURITIES_F, fmean, bc_type='natural')(np.arange(1,years+1)) / 100.0
    sims_all = np.vstack([mean_cs, sims_cs])

    # Snapshot scenarios
    if (w-dynamic_start+1) % SCENARIO_SAVING == 0:
        df_snap = pd.DataFrame(sims_cs, columns=np.arange(1,years+1))
        df_snap.insert(0,'date', test)
        df_snap.insert(0,'sim_id', np.arange(1,N_SIM+1))
        all_scenarios.append(df_snap)

    # PV & VaR calculation
    total_pv = np.zeros((n_ports, N_SIM+1))
    t_vec = np.arange(1, years+1)
    for s in range(N_SIM+1):
        dfs = 1.0/((1.0 + sims_all[s])**t_vec)
        for p in range(n_ports):
            total_pv[p,s] = np.sum((assets[p] - liabs[p]) * dfs)
    diffs = total_pv[:,1:] - total_pv[:,:1]
    var_vals = -np.quantile(diffs, QUANTILE_LEVEL, axis=1)
    risk_results.append({
        'Test_Date': test,
        **{f'VaR_Portfolio{p}': var_vals[p] for p in range(n_ports)}
    })

# =============================================================================
# 7. Save Results & Dynamic Parameters
# =============================================================================
risk_df = pd.DataFrame(risk_results)
risk_df.to_csv(OUTPUT_RISK, index=False)
print('Saved VaR results to', OUTPUT_RISK)

if all_scenarios:
    scen_df = pd.concat(all_scenarios, ignore_index=True)
    scen_df.to_csv(SCENARIO_OUT, index=False)
    print('Saved scenario snapshots to', SCENARIO_OUT)
else:
    print('No scenario snapshots collected')

# Save final dynamic model parameters
param_dict = parameter_dict(model)
param_numpy = {k: v.numpy() for k, v in param_dict.items()}
np.savez(DYNAMIC_PARAMS_OUT, **param_numpy)
print('Saved dynamic model parameters to', DYNAMIC_PARAMS_OUT)