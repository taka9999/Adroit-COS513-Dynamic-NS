import os
os.environ["GPFLOW_CHECK_SHAPES"] = "0"

import numpy as np
import pandas as pd
import tensorflow as tf
tf.config.set_visible_devices([], device_type='GPU')

import gpflow
from gpflow.optimizers import Scipy
from gpflow.utilities import parameter_dict
from scipy.interpolate import CubicSpline


# file paths
wd = os.path.dirname(os.path.abspath(__file__)) + "/"
input_yields = "daily_smith_wilson_20000101_.csv"
input_portfolio = "sample_portfolio.csv"
hyperparam_file = "GP_batch_hyperparams_1-week_v1.npz"
output_risk = "GP_1-week_risk_v1.csv"

# parameters
calibration_start_date = '2000-01-01'
calibration_end_date   = '2001-02-01'
window_size       = 252
forecast_horizon  = 5
pred_time = 1.0 + forecast_horizon / (window_size-1)
n_sim             = 3000
quantile_level    = 0.05

# ================================
# load and preprocess yield data
# ================================
maturities = ['1','5','7','10','15','20','25','30','40']
df = pd.read_csv(wd + input_yields, parse_dates=["Date"])
for col in maturities:
    df[col] = pd.to_numeric(df[col], errors='coerce') * 100
calib_df = (
    df[(df["Date"] >= calibration_start_date) & (df["Date"] <= calibration_end_date)]
    .set_index("Date")
#    .resample("W-FRI")
#    .last()
)
calib_df = calib_df.fillna(method='ffill')
backtest_dates = calib_df.index
num_windows = len(backtest_dates) - window_size - forecast_horizon + 1

# utility function to build long format data
def build_long_format(window_Y, maturities_float):
    win_size, n_tasks = window_Y.shape
    X_list, Y_list = [], []
    for t in range(win_size):
        time_norm = t / (win_size - 1) if win_size > 1 else 0.0
        for i in range(n_tasks):
            X_list.append([time_norm, maturities_float[i], i])
            Y_list.append(window_Y[t, i])
    return np.array(X_list), np.array(Y_list).reshape(-1, 1)

maturities_float = np.array([float(m) for m in maturities])
num_tasks = len(maturities)

# ================================
# kernel setting
# ================================
# 時間軸のカーネル
k_time_rbf = gpflow.kernels.RBF(active_dims=[0])
k_time_linear = gpflow.kernels.Linear(active_dims=[0])
k_time_rq = gpflow.kernels.RationalQuadratic(active_dims=[0])
k_time = k_time_rbf + k_time_linear + k_time_rq

# 満期軸のカーネル
k_maturity_rbf = gpflow.kernels.RBF(active_dims=[1])
k_maturity_linear = gpflow.kernels.Linear(active_dims=[1])
k_maturity_matern = gpflow.kernels.Matern32(active_dims=[1])
k_maturity_rq = gpflow.kernels.RationalQuadratic(active_dims=[1])
k_maturity = k_maturity_rbf + k_maturity_linear + k_maturity_matern + k_maturity_rq

# 時間と満期の相互作用
k_time_maturity = k_time * k_maturity

# 和の基本カーネル
base_kernel = k_time + k_maturity + k_time_maturity
# タスク（各満期）に対するCoregionカーネル
coreg = gpflow.kernels.Coregion(output_dim=num_tasks, rank=1, active_dims=[2])
# 最終的なカーネル
kernel = base_kernel * coreg

# ================================
# SVGP learning set up
# ================================
num_inducing = 40
# yield prediction
def predict_yield_curve(model, maturities_float, pred_time):
    X_test_list = np.array([[pred_time, m, i] for i, m in enumerate(maturities_float)])
    X_test = np.array(X_test_list)
    X_test_tf = tf.convert_to_tensor(X_test, dtype=tf.float64)
    f_mean, f_cov = model.predict_f(X_test_tf, full_cov=True)
    return f_mean.numpy().flatten(), f_cov
# ================================
# load portfolio data
# ================================
years = 50
n_portfolios = 3

portfolio_assets = np.zeros((n_portfolios, years))
portfolio_liabilities = np.zeros((n_portfolios, years))

def load_portfolios_from_csv(file_path, years=50, n_portfolios=3):
    df = pd.read_csv(file_path)
    
    portfolio_assets = np.zeros((n_portfolios, years))
    portfolio_liabilities = np.zeros((n_portfolios, years))
    
    for i in range(n_portfolios):
        asset_col = f"A{i+1}"
        liability_col = f"L{i+1}"
        portfolio_assets[i] = df[asset_col].values[:years]
        portfolio_liabilities[i] = df[liability_col].values[:years]
    
    return portfolio_assets, portfolio_liabilities

portfolio_assets, portfolio_liabilities = load_portfolios_from_csv(wd + input_portfolio, years=years, n_portfolios=n_portfolios)

def compute_portfolio_pv(asset_cf, liability_cf, discount_factors):
    net_cf = asset_cf - liability_cf
    pv = 0.0
    for t in range(len(net_cf)):
        pv += net_cf[t] * discount_factors[t]
    return pv

# ================================
# yield curve generation and risk calculation
# ================================

x_known   = np.array([1,5,7,10,15,20,25,30,40], dtype=float)
x_interp  = np.arange(1, years+1)

risk_results = []

for i in range(num_windows):
    window_start = backtest_dates[i]
    window_end   = backtest_dates[i + window_size - 1]
    test_date    = backtest_dates[i + window_size]
    
    print(f"ウィンドウ {i+1}/{num_windows}: 訓練期間 {window_start.date()}～{window_end.date()}、テスト日: {test_date.date()}")

    # --- GP フィッティング & 予測シナリオ生成 ---
    window_Y = calib_df.loc[window_start:window_end][maturities].values
    X_train, Y_train = build_long_format(window_Y, maturities_float)
    X_train_tf = tf.convert_to_tensor(X_train, dtype=tf.float64)
    Y_train_tf = tf.convert_to_tensor(Y_train, dtype=tf.float64)

    # inducing points
    perm = np.random.permutation(X_train.shape[0])[:num_inducing]
    Z = tf.convert_to_tensor(X_train[perm], dtype=tf.float64)

    model = gpflow.models.SVGP(kernel, gpflow.likelihoods.Gaussian(), Z)
    Scipy().minimize(
        model.training_loss_closure((X_train_tf, Y_train_tf)),
        variables=model.trainable_variables,
        options=dict(maxiter=500)
    )
    
    param_dict  = parameter_dict(model)
    param_numpy = {k: v.numpy() for k,v in param_dict.items()}
    np.savez(wd + hyperparam_file, **param_numpy)
    print("Saved batch hyperparameters to", hyperparam_file)

    # 平均と共分散
    f_mean, f_cov = predict_yield_curve(model, maturities_float, pred_time)
    f_cov_np = f_cov.numpy()
    if f_cov_np.ndim == 3 and f_cov_np.shape[0] == 1:
        f_cov_np = f_cov_np[0]

    # 多変量正規分布から n_sim シナリオを直接サンプリング
    sims = np.random.multivariate_normal(f_mean, f_cov_np, size=n_sim)

    cs_list = [CubicSpline(x_known, row, bc_type='natural')(x_interp) for row in sims]    
    interp_yields = np.vstack(cs_list)  # shape (n_sim, years)
    interp_yields = interp_yields / 100.0

    cs_mean = CubicSpline(x_known, f_mean, bc_type='natural')(x_interp)
    cs_mean = cs_mean / 100.0
    cs_mean2 = np.array([cs_mean])
    
    interp_yields = np.vstack([cs_mean2, interp_yields])
    
    # 各シナリオの PV 計算
    total_pv = np.zeros((n_portfolios, n_sim+1))
    for s in range(n_sim+1):
        dfs = 1.0 / (1.0 + interp_yields[s])**(np.arange(1, years+1))
        for p in range(n_portfolios):
            net_cf = portfolio_assets[p] - portfolio_liabilities[p]
            total_pv[p, s] = np.sum(net_cf * dfs)

    diffs = total_pv[:, 1:] - total_pv[:, :1]
    var_vals = -np.quantile(diffs, quantile_level, axis=1)

    # 結果格納
    risk_results.append({
        "Test_Date": test_date,
        **{f"VaR_Portfolio{p}": var_vals[p] for p in range(n_portfolios)}
    })

    tf.keras.backend.clear_session()

# --- リスク結果のみ出力 ---
risk_df = pd.DataFrame(risk_results)
risk_df.to_csv(wd+output_risk, index=False)