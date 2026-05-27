import os
# Disable GPflow shape checks before importing gpflow
os.environ["GPFLOW_CHECK_SHAPES"] = "0"
os.environ["CHECK_SHAPES"] = "False"

import tensorflow as tf
tf.config.set_visible_devices([], device_type='GPU')

import numpy as np
import pandas as pd
import gpflow
from scipy.interpolate import CubicSpline

# file paths
wd = os.path.dirname(os.path.abspath(__file__)) + "/"
input_yields    = "daily_smith_wilson_20000101_.csv"
input_portfolio = "sample_portfolio.csv"
input_hyperparams = "GP_batch_hyperparams_1-year_v1.npz"
output_risk     = "DGP_1-year_risk_v1.csv"
scenario_output = "DGP_IR_scenarios_1-year_v1.csv"
scenario_saving = 12

# parameters
cal_start      = "2000-01-01"
cal_end        = "2024-12-31"
window_size    = 60
forecast_horizon = 12
pred_time      = 1.0 + forecast_horizon / (window_size - 1)
n_sim          = 3000
quantile_level = 0.05

# load & preprocess yield data
maturities = ['1','5','7','10','15','20','25','30','40']
df = pd.read_csv(wd + input_yields, parse_dates=["Date"])
for col in maturities:
    df[col] = pd.to_numeric(df[col], errors='coerce') * 100.0
calib_df = (
    df[(df["Date"] >= cal_start) & (df["Date"] <= cal_end)]
      .set_index("Date")
      .resample("M").last()
)
calib_df = calib_df.fillna(method='ffill')
backtest_dates = calib_df.index
num_windows = len(backtest_dates) - window_size - forecast_horizon + 1

# utility: long‐format builder
maturities_float = np.array([float(m) for m in maturities])
num_tasks = len(maturities)
def build_long_format(window_Y):
    X_list, Y_list = [], []
    win, tasks = window_Y.shape
    for t in range(win):
        time_norm = t / (win - 1) if win > 1 else 0.0
        for j in range(tasks):
            X_list.append([time_norm, maturities_float[j], j])
            Y_list.append(window_Y[t, j])
    return np.array(X_list), np.array(Y_list).reshape(-1,1)

# kernel constructor
def make_kernel():
    k_time = (gpflow.kernels.RBF(1, active_dims=[0]) +
              gpflow.kernels.Linear(1, active_dims=[0]) +
              gpflow.kernels.RationalQuadratic(1, active_dims=[0]))
    k_mat  = (gpflow.kernels.RBF(1, active_dims=[1]) +
              gpflow.kernels.Linear(1, active_dims=[1]) +
              gpflow.kernels.Matern32(1, active_dims=[1]) +
              gpflow.kernels.RationalQuadratic(1, active_dims=[1]))
    base   = k_time + k_mat + k_time * k_mat
    coreg  = gpflow.kernels.Coregion(output_dim=num_tasks, rank=1, active_dims=[2])
    return base * coreg

kernel = make_kernel()

# SVGP model (single latent GP) & optimizer
num_inducing = 40
Z0 = tf.convert_to_tensor(np.zeros((num_inducing,3)), dtype=tf.float64)
model = gpflow.models.SVGP(
    kernel=kernel,
    likelihood=gpflow.likelihoods.Gaussian(),
    inducing_variable=Z0,
    num_latent_gps=1,
    whiten=True,
)
adam_opt = tf.optimizers.Adam(learning_rate=0.0001)

import numpy as np
import tensorflow as tf
from gpflow.utilities import multiple_assign


loaded = np.load(wd + input_hyperparams)

assign_dict = {
    key: tf.convert_to_tensor(loaded[key], dtype=tf.float64)
    for key in loaded
    #if not key.startswith("inducing_variable")
}
multiple_assign(model, assign_dict)
print("Loaded batch hyperparameters into online_model")


# online update step: Adam updates q_mu, q_sqrt, and hyperparameters together
def online_update_step(x_batch, y_batch):
    with tf.GradientTape() as tape:
        loss = model.training_loss((x_batch, y_batch))
    grads = tape.gradient(loss, model.trainable_variables)
    adam_opt.apply_gradients(zip(grads, model.trainable_variables))
    return loss

# initialize model on first window
window0 = calib_df.iloc[:window_size][maturities].values
X0, Y0 = build_long_format(window0)
# pick inducing points from initial window
perm = np.random.permutation(len(X0))[:num_inducing]
model.inducing_variable.Z.assign(X0[perm])

# stream through initial window: t=0…window_size-1
X0_tf = tf.convert_to_tensor(X0, dtype=tf.float64)
Y0_tf = tf.convert_to_tensor(Y0, dtype=tf.float64)
for t in range(window_size):
    x_b = X0_tf[t:t+1]
    y_b = Y0_tf[t:t+1]
    online_update_step(x_b, y_b)

# define predict_yield → returns (fmean, covariance_2d)
def predict_yield(model, pred_time):
    Xtest = np.array([[pred_time, m, j] for j,m in enumerate(maturities_float)])
    fmean_tf, fcov_tf = model.predict_f(
        tf.convert_to_tensor(Xtest, dtype=tf.float64),
        full_cov=True
    )
    fmean = fmean_tf.numpy().flatten()
    fcov  = fcov_tf.numpy()
    if fcov.ndim == 3:
        fcov = fcov[0]
    return fmean, fcov

# load portfolio cashflows
port_df = pd.read_csv(wd + input_portfolio)
years, n_ports = 50, 3
assets = np.vstack([port_df[f"A{i+1}"][:years].values for i in range(n_ports)])
liabs  = np.vstack([port_df[f"L{i+1}"][:years].values for i in range(n_ports)])

# backtest loop: for each test date i
risk_results = []
all_scenarios = []
for i in range(num_windows):
    print(f"window {i+1}/{num_windows} を処理中")
    start = backtest_dates[i]
    end   = backtest_dates[i + window_size - 1]
    test  = backtest_dates[i + window_size]

    # build the window i's yields
    window_Y = calib_df.loc[start:end][maturities].values
    
    #X_window, _ = build_long_format(window_Y)
    #perm_Z = np.random.permutation(X_window.shape[0])[:num_inducing]
    #model.inducing_variable.Z.assign(X_window[perm_Z])

    # dynamic update: feed the new week's observations (last row of window)
    y_new = window_Y[-1, :].reshape(-1,1)
    x_new = np.array([[1.0, m, j] for j,m in enumerate(maturities_float)])
    online_update_step(
        tf.convert_to_tensor(x_new, dtype=tf.float64),
        tf.convert_to_tensor(y_new, dtype=tf.float64),
    )

    # predict and scenario generation
    fmean, cov2d = predict_yield(model, pred_time)
    cov2d = 0.5 * (cov2d + cov2d.T)
    eigvals, eigvecs = np.linalg.eigh(cov2d)
    eigvals = np.clip(eigvals, 1e-8, None)
    cov2d_psd = (eigvecs * eigvals) @ eigvecs.T
    #cov2d += 1e-5 * np.eye(cov2d.shape[0])
    sims = np.random.multivariate_normal(fmean, cov2d_psd, size=n_sim)

    # interpolate to annual cashflow times (1…years)
    sims_cs = np.vstack([
        CubicSpline(maturities_float, s, bc_type='natural')(np.arange(1,years+1))
        for s in sims
    ]) / 100.0
    mean_cs = CubicSpline(maturities_float, fmean, bc_type='natural')(np.arange(1,years+1)) / 100.0
    sims_all = np.vstack([mean_cs, sims_cs])
    
    if (i + 1) % scenario_saving == 0:
        date_str = test.strftime('%Y%m%d')
        step_str = f"{i+1:03d}"
        year_cols = list(range(1, years+1))
        scen_df = pd.DataFrame(sims_cs, columns=year_cols)
        scen_df.insert(0, "sim_id", np.arange(1, n_sim+1))
        scen_df.insert(1, "date", test)
        all_scenarios.append(scen_df)

    # compute PVs and VaR
    total_pv = np.zeros((n_ports, n_sim+1))
    t_vec = np.arange(1, years+1)
    for s in range(n_sim+1):
        # discrete discount factors
        dfs = 1.0 / ((1.0 + sims_all[s]) ** t_vec)
        for p in range(n_ports):
            total_pv[p, s] = np.sum((assets[p] - liabs[p]) * dfs)
    diffs = total_pv[:,1:] - total_pv[:,:1]
    var_vals = -np.quantile(diffs, quantile_level, axis=1)

    risk_results.append({
        "Test_Date": test,
        **{f"VaR_Portfolio{p}": var_vals[p] for p in range(n_ports)}
    })
    
    loss = online_update_step(x_new, y_new)
    lscale = model.kernel.kernels[0].kernels[0].lengthscales.numpy()
    var = model.likelihood.variance.numpy()
    print(f"window {i}: loss={loss:.3f}, lengthscale={lscale:.3f}, noise_var={var:.5f}")

    # clear session to free TF memory
    #tf.keras.backend.clear_session()

# save results
pd.DataFrame(risk_results).to_csv(wd + output_risk, index=False)
if all_scenarios:
    result = pd.concat(all_scenarios, ignore_index=True)
    result.to_csv(wd + scenario_output, index=False)
    print(f"Saved all scenarios ({len(all_scenarios)} snapshots) to {scenario_output}")
else:
    print("No scenarios were collected.")