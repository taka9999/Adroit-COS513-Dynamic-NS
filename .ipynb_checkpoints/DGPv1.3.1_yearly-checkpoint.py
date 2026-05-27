#!/usr/bin/env python3
import os
# suppress TensorFlow and GPflow log noise
os.environ.update({
    "GPFLOW_CHECK_SHAPES": "0",
    "TF_CPP_MIN_LOG_LEVEL": "2",
})

import warnings
warnings.filterwarnings("ignore")  # ignore Python warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

# Force CPU-only
tf.config.set_visible_devices([], device_type='GPU')

import gpflow
from gpflow.utilities import parameter_dict
import gpflow.utilities as gfu

import logging
from functools import partial
# use thread-based pool to avoid multiprocessing warnings
from multiprocessing.dummy import Pool as ThreadPool

# suppress TensorFlow logger
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# ========================
# file paths
# ========================
wd = os.path.dirname(os.path.abspath(__file__)) + "/"
input_yields       = "daily_smith_wilson_20000101_.csv"
output_yields      = "DGP1.3_historical_yearly_202303.csv"
output_hyperparams = "hyperparams_yearly_1.3.npz"
output_model       = "DGP1.3_historical_yearly_202303"
yield_image        = "yield_curve_simulation_1.3.png"

# ========================
# data loading & preprocessing
# ========================
maturities = ['1','5','7','10','15','20','25','30','40']
df = (
    pd.read_csv(wd + input_yields, parse_dates=["Date"] )
      .set_index("Date")
      .resample("W-FRI").last()
      .ffill()
      .reset_index()
)
for col in maturities:
    df[col] = pd.to_numeric(df[col], errors='coerce') * 100.0

train_df = df[df["Date"] < "2023-03-31"].reset_index(drop=True)
test_df  = df[df["Date"] >= "2023-03-31"].reset_index(drop=True)

maturities_float = np.array([float(m) for m in maturities])
num_tasks = len(maturities)

window_Y = train_df[maturities].values

# ========================
# build long-format data
# ========================
def build_long_format(window_Y, maturities_float):
    win_size, n_tasks = window_Y.shape
    X, Y = [], []
    for t in range(win_size):
        time_norm = t / (win_size - 1) if win_size > 1 else 0.0
        for i in range(n_tasks):
            X.append([time_norm, maturities_float[i], i])
            Y.append(window_Y[t, i])
    return np.array(X), np.array(Y).reshape(-1,1)

X_train, Y_train = build_long_format(window_Y, maturities_float)
X_train_tf = tf.convert_to_tensor(X_train, dtype=tf.float64)
Y_train_tf = tf.convert_to_tensor(Y_train, dtype=tf.float64)

# ========================
# define kernels
# ========================
k_time = (
    gpflow.kernels.RBF(active_dims=[0])
  + gpflow.kernels.Linear(active_dims=[0])
  + gpflow.kernels.RationalQuadratic(active_dims=[0])
)
k_matur = (
    gpflow.kernels.RBF(active_dims=[1])
  + gpflow.kernels.Linear(active_dims=[1])
  + gpflow.kernels.Matern32(active_dims=[1])
  + gpflow.kernels.RationalQuadratic(active_dims=[1])
)
base_kernel     = k_time + k_matur + (k_time * k_matur)
coregion_kernel = gpflow.kernels.Coregion(output_dim=num_tasks, rank=1, active_dims=[2])
kernel = base_kernel * coregion_kernel

# ========================
# SVGP initial train
# ========================
num_inducing = 20
perm = np.random.permutation(X_train.shape[0])[:num_inducing]
Z = tf.convert_to_tensor(X_train[perm], dtype=tf.float64)

model = gpflow.models.SVGP(kernel, gpflow.likelihoods.Gaussian(), Z)
opt = gpflow.optimizers.Scipy()
opt.minimize(
    model.training_loss_closure((X_train_tf, Y_train_tf)),
    variables=model.trainable_variables,
    options=dict(maxiter=10)
)

# ========================
# prediction helper
# ========================
def predict_yield_curve(model, maturities_float, pred_time):
    X = np.array([[pred_time, m_, i] for i,m_ in enumerate(maturities_float)])
    X_tf = tf.convert_to_tensor(X, dtype=tf.float64)
    mean, cov = model.predict_f(X_tf, full_cov=True)
    return mean.numpy().flatten(), cov

# ========================
# simulation per path
# ========================
def simulate_path(sim_id, window_Y_init, maturities_float, T, online_update=False):
    window = window_Y_init.copy()
    X_s, Y_s = build_long_format(window, maturities_float)
    X_tf_s = tf.convert_to_tensor(X_s, dtype=tf.float64)
    Y_tf_s = tf.convert_to_tensor(Y_s, dtype=tf.float64)
    perm_s = np.random.permutation(X_s.shape[0])[:num_inducing]
    Z_s = tf.convert_to_tensor(X_s[perm_s], dtype=tf.float64)
    m_s = gpflow.models.SVGP(kernel, gpflow.likelihoods.Gaussian(), Z_s)
    opt.minimize(
        m_s.training_loss_closure((X_tf_s, Y_tf_s)),
        variables=m_s.trainable_variables,
        options=dict(maxiter=500)
    )
    # save hyperparams
    params = parameter_dict(model)
    np.savez(wd + output_hyperparams,
             **{k: v.numpy() for k,v in params.items()})
    print(f"[{sim_id}] hyperparams saved")

    for t in range(T):
        pt = 1.0 + (t+1)/T
        mu, Sigma = predict_yield_curve(m_s, maturities_float, pt)
        Sigma = Sigma.numpy()
        if Sigma.ndim == 3 and Sigma.shape[0] == 1:
            Sigma = Sigma[0]
        y_sim = np.random.multivariate_normal(mu, Sigma)
        window = np.vstack([window[1:], y_sim.reshape(1,-1)])
        if online_update:
            X_s, Y_s = build_long_format(window, maturities_float)
            X_tf_s = tf.convert_to_tensor(X_s, dtype=tf.float64)
            Y_tf_s = tf.convert_to_tensor(Y_s, dtype=tf.float64)
            m_s.data = (X_tf_s, Y_tf_s)
            opt.minimize(
                m_s.training_loss_closure((X_tf_s, Y_tf_s)),
                variables=m_s.trainable_variables,
                options=dict(maxiter=20)
            )
    tf.keras.backend.clear_session()
    return window[-1,:]

# ========================
# main simulation loop
# ========================
if __name__ == "__main__":
    T = 1
    total_sim  = 100
    batch_size = 50
    n_batches  = (total_sim + batch_size - 1) // batch_size
    results    = []

    func = partial(simulate_path,
                   window_Y_init=window_Y,
                   maturities_float=maturities_float,
                   T=T,
                   online_update=False)

    for b in range(n_batches):
        start = b * batch_size
        end   = min(start + batch_size, total_sim)
        print(f"Batch {b+1}/{n_batches}: sims {start}-{end-1}")
        with ThreadPool(processes=os.cpu_count()) as pool:
            batch_res = pool.map(func, range(start, end))
        results.extend(batch_res)
        np.save(f"final_simulated_yield_curves_batch{b+1}.npy", np.array(batch_res))
        print(f"Batch {b+1} saved")

    final_curves = np.array(results)

    # risk calc & plotting
    idx10 = maturities_float.tolist().index(10.0)
    y10   = final_curves[:, idx10]
    VaR   = np.percentile(y10, 99.5)
    base  = np.mean(final_curves, axis=0)
    shift = VaR - base[idx10]
    charge= 1000.0 * max(shift, 0)
    print(f"1yr VaR (10y): {VaR:.4f}, Risk Charge: {charge:.2f}")

    up   = np.percentile(final_curves, 99.5, axis=0)
    down = np.percentile(final_curves, 0.5, axis=0)
    
    plt.figure(figsize=(10,6))
    for _ in range(50):
        plt.plot(maturities_float, 
                 final_curves[np.random.randint(len(results))], 
                 alpha=0.3)
    plt.plot(maturities_float, base, 'r-', linewidth=3, label='Base')
    plt.plot(maturities_float, up, 'bo--', label='Stress up')
    plt.plot(maturities_float, down, 'go--', label='Stress down')
    plt.xlabel("Maturity (years)")
    plt.ylabel("Yield (%)")
    plt.legend()
    plt.grid(True)
    plt.savefig(wd + yield_image)
    plt.close()

    pd.DataFrame(final_curves, columns=maturities) \
      .to_csv(wd + output_yields, index=False)

    gfu.save_model(model, wd + output_model)
