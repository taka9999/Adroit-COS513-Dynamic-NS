import os
os.environ["GPFLOW_CHECK_SHAPES"] = "0"  # shape チェックを無効化

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
tf.config.set_visible_devices([], device_type='GPU')

import gpflow
import gpflow.optimizers
from gpflow.utilities import parameter_dict
import gpflow.utilities as gfu
import logging
from functools import partial
from multiprocessing import Pool

logging.getLogger("tensorflow").setLevel(logging.ERROR)

# GPUアクセラレーションの設定
#physical_devices = tf.config.list_physical_devices('GPU')
#if physical_devices:
#    tf.config.experimental.set_memory_growth(physical_devices[0], True)

# file paths
wd = os.path.dirname(os.path.abspath(__file__)) + "/"
input_yields    = "daily_smith_wilson_20000101_.csv"
output_yields     = "DGP1.3_historical_yearly_202303.csv"
output_hyperparams = "hyperparams_yearly_1.3.npz"
output_model   = "DGP1.3_historical_yearly_202303"

yield_image  = "yield_curve_simulation_1.3.png"


cal_start      = "2000-01-01"
cal_end        = "2024-12-31"


# ==============================================================================
# 1. load the data
# ==============================================================================
#maturities = ['1','5','7','10','15','20','25','30','40']
#df = pd.read_csv("/Users/taka/Library/CloudStorage/GoogleDrive-ktaka8128@gmail.com/My Drive/Princeton/Spring2025/COS513/Final/DGPinput_JPY_long_add40.csv")
#df["Date"] = pd.to_datetime(df["Date"])
# multipy by 100 to convert to percentage
#for col in maturities:
#    df[col] = pd.to_numeric(df[col], errors='coerce') * 100
maturities = ['1','5','7','10','15','20','25','30','40']
df = pd.read_csv(wd + input_yields, parse_dates=["Date"])
for col in maturities:
    df[col] = pd.to_numeric(df[col], errors='coerce') * 100.0
df = (
    pd.read_csv(wd + input_yields, parse_dates=["Date"])
      .set_index("Date")
      .resample("W-FRI").last()
      .ffill()
      .reset_index()
)

# 学習期間とテスト期間の設定
train_df = df[df["Date"] < "2023-03-31"].reset_index(drop=True)
test_df  = df[df["Date"] >= "2023-03-31"].reset_index(drop=True)

maturities_float = np.array([float(m) for m in maturities])
num_tasks = len(maturities)

# ==============================================================================
# 2. training data
# ==============================================================================
window_size = len(train_df)
window_Y = train_df[maturities].values
# window_size = 52
# window_Y = train_df[maturities].values[-window_size:]

def build_long_format(window_Y, maturities_float):
    """
    入力：window_Y (window_size, num_tasks)
    出力：X (N, 3) と Y (N, 1)
    各サンプルは [normalized_time, maturity, task_index] の形式
    """
    win_size, n_tasks = window_Y.shape
    X_list, Y_list = [], []
    for t in range(win_size):
        time_norm = t / (win_size - 1) if win_size > 1 else 0.0
        for i in range(n_tasks):
            X_list.append([time_norm, maturities_float[i], i])
            Y_list.append(window_Y[t, i])
    X = np.array(X_list)
    Y = np.array(Y_list).reshape(-1, 1)
    return X, Y

X_train, Y_train_multi = build_long_format(window_Y, maturities_float)
X_train_tf = tf.convert_to_tensor(X_train, dtype=tf.float64)
Y_train_tf = tf.convert_to_tensor(Y_train_multi, dtype=tf.float64)

# ==============================================================================
# 3. kernel
# ==============================================================================
# 時間軸に対して：RBF + Periodic + Linear カーネル
k_time_rbf = gpflow.kernels.RBF(active_dims=[0])
#k_time_periodic = gpflow.kernels.Periodic(active_dims=[0])
k_time_linear = gpflow.kernels.Linear(active_dims=[0])
k_time_rq = gpflow.kernels.RationalQuadratic(active_dims=[0])
k_time = k_time_rbf + k_time_linear + k_time_rq
#k_time = k_time_rbf + k_time_periodic + k_time_linear

# 満期軸に対して：RBF + Linear + Matern32
k_maturity_rbf = gpflow.kernels.RBF(active_dims=[1])
k_maturity_linear = gpflow.kernels.Linear(active_dims=[1])
k_maturity_matern = gpflow.kernels.Matern32(active_dims=[1])
k_maturity_rq = gpflow.kernels.RationalQuadratic(active_dims=[1])
k_maturity = k_maturity_rbf + k_maturity_linear + k_maturity_matern + k_maturity_rq

# 時間と満期の相互作用も考慮（積の項）
k_time_maturity = k_time * k_maturity

# 基底カーネル：和と積の両方を組み合わせる
base_kernel = k_time + k_maturity + k_time_maturity

# タスク（イールドカーブ各種満期）に対する Coregion カーネル
coreg = gpflow.kernels.Coregion(output_dim=num_tasks, rank=1, active_dims=[2])

# 最終的なカーネル
kernel = base_kernel * coreg

# ==============================================================================
# 4. setting inducing points using validational inference
# ==============================================================================
num_inducing = 20
perm = np.random.permutation(X_train.shape[0])[:num_inducing]
Z = tf.convert_to_tensor(X_train[perm], dtype=tf.float64)

# SVGP モデルの構築（初期最適化の反復回数を増やしてより入念な最適化を実施）
model = gpflow.models.SVGP(kernel, gpflow.likelihoods.Gaussian(), Z)
opt = gpflow.optimizers.Scipy()
opt.minimize(model.training_loss_closure((X_train_tf, Y_train_tf)),
             variables=model.trainable_variables,
             options=dict(maxiter=500))  # 反復回数を増加

# ==============================================================================
# 5. predicting function
# ==============================================================================
def predict_yield_curve(model, maturities_float, pred_time):
    X_test_list = [[pred_time, m, i] for i, m in enumerate(maturities_float)]
    X_test = np.array(X_test_list)
    X_test_tf = tf.convert_to_tensor(X_test, dtype=tf.float64)
    f_mean, f_cov = model.predict_f(X_test_tf, full_cov=True)
    return f_mean.numpy().flatten(), f_cov

# ==============================================================================
# 6. function to parallel simulation
# ==============================================================================
def simulate_path(sim_id, window_Y_initial, maturities_float, T, online_update=False):
    
    window_Y_sim = window_Y_initial.copy()
    
    X_train_sim, Y_train_multi_sim = build_long_format(window_Y_sim, maturities_float)
    X_train_sim_tf = tf.convert_to_tensor(X_train_sim, dtype=tf.float64)
    Y_train_sim_tf = tf.convert_to_tensor(Y_train_multi_sim, dtype=tf.float64)
    
    # setting inducing points
    perm = np.random.permutation(X_train_sim.shape[0])[:num_inducing]
    Z_sim = tf.convert_to_tensor(X_train_sim[perm], dtype=tf.float64)
    
    model_sim = gpflow.models.SVGP(kernel, gpflow.likelihoods.Gaussian(), Z_sim)
    opt = gpflow.optimizers.Scipy()
    opt.minimize(model_sim.training_loss_closure((X_train_sim_tf, Y_train_sim_tf)),
                 variables=model_sim.trainable_variables,
                 options=dict(maxiter=500))
    
    param_dict  = parameter_dict(model)
    param_numpy = {k: v.numpy() for k,v in param_dict.items()}
    np.savez(wd + output_hyperparams, **param_numpy)
    print("Saved batch hyperparameters to", output_hyperparams)

    
    
    # 1 step ahead prediction
    for t in range(T):
        pred_time = 1.0 + (t+1)/T  # 学習時の正規化スケールを考慮
        f_mean, f_cov = predict_yield_curve(model_sim, maturities_float, pred_time)
        f_cov_np = f_cov.numpy()
        if f_cov_np.ndim == 3 and f_cov_np.shape[0] == 1:
            f_cov_np = f_cov_np[0]
        simulated_yield = np.random.multivariate_normal(f_mean, f_cov_np)
        window_Y_sim = np.vstack([window_Y_sim[1:], simulated_yield.reshape(1, -1)])
        
        if online_update:
            # 更新後のデータ再構築とモデルのオンライン更新
            X_train_sim, Y_train_multi_sim = build_long_format(window_Y_sim, maturities_float)
            X_train_sim_tf = tf.convert_to_tensor(X_train_sim, dtype=tf.float64)
            Y_train_sim_tf = tf.convert_to_tensor(Y_train_multi_sim, dtype=tf.float64)
            perm = np.random.permutation(X_train_sim.shape[0])[:num_inducing]
            Z_sim = tf.convert_to_tensor(X_train_sim[perm], dtype=tf.float64)
            model_sim.data = (X_train_sim_tf, Y_train_sim_tf)
            opt.minimize(model_sim.training_loss_closure((X_train_sim_tf, Y_train_sim_tf)),
                         variables=model_sim.trainable_variables,
                         options=dict(maxiter=20))
        # online_update=False
    tf.keras.backend.clear_session()
    return window_Y_sim[-1, :]

# ==============================================================================
# 7. parallel simulation
# ==============================================================================
if __name__ == '__main__':
    T = 1
    total_sim = 3
    batch_size = 50
    n_batches = total_sim // batch_size
    all_results = []

    # online_update= False
    simulate_func = partial(simulate_path, window_Y_initial=window_Y,
                            maturities_float=maturities_float, T=T, online_update=False)

    for b in range(n_batches):
        print(f"バッチ {b+1} / {n_batches} を実行中...")
        with Pool(processes=4) as pool:
            batch_results = pool.map(simulate_func, range(b * batch_size, (b+1)*batch_size))
        all_results.extend(batch_results)
        np.save(f"final_simulated_yield_curves_batch{b+1}.npy", np.array(batch_results))
        print(f"バッチ {b+1} の結果を保存しました。")

    final_simulated_yield_curves = np.array(all_results)  # shape: (total_sim, num_tasks)

    # ==============================================================================
    # 8. sample risk charge (VaR regarding 10-year yield)
    # ==============================================================================
    try:
        idx_10 = maturities_float.tolist().index(10.0)
    except ValueError:
        idx_10 = num_tasks // 2
    yield_10_sim = final_simulated_yield_curves[:, idx_10]
    VaR_annual = np.percentile(yield_10_sim, 99.5)
    sim_base_yield = np.mean(final_simulated_yield_curves, axis=0)
    risk_shift = VaR_annual - sim_base_yield[idx_10]
    exposure = 1000.0
    risk_charge = exposure * (risk_shift if risk_shift > 0 else 0)
    print(f"Annual (1-year) VaR for 10-year yield: {VaR_annual:.4f}")
    print(f"Annual Risk Charge (10-year yield shift): {risk_charge:.2f}")

    # ==============================================================================
    # 9. plot
    # ==============================================================================
    stressed_curve_up = np.percentile(final_simulated_yield_curves, 99.5, axis=0)
    stressed_curve_down = np.percentile(final_simulated_yield_curves, 0.5, axis=0)

    plt.figure(figsize=(10,6))
    for i in range(50):
        plt.plot(maturities_float, final_simulated_yield_curves[np.random.randint(total_sim)], color='gray', alpha=0.3)
    plt.plot(maturities_float, sim_base_yield, color='red', linewidth=3, label='Base Yield Curve (1-year)')
    plt.plot(maturities_float, stressed_curve_up, 'bo--', label='Stress Curve (99.5th)')
    plt.plot(maturities_float, stressed_curve_down, 'go--', label='Stress Curve (0.5th)')
    plt.xlabel("Maturity (years)")
    plt.ylabel("Yield (%)")
    plt.title("1-Year Ahead Yield Curve Prediction & Stress Scenarios (GPflow SVGP)")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.savefig(wd + yield_image)
    plt.close()

    # ==============================================================================

    results_df = pd.DataFrame(final_simulated_yield_curves, columns=maturities)
    results_df.to_csv(wd + output_yields, index=False)
        
    gfu.save_model(model, wd + output_model)