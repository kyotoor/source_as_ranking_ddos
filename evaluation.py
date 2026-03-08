import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import pickle
    import pandas as pd
    import joblib
    from sklearn.metrics import mean_absolute_percentage_error
    from sklearn.metrics import mean_squared_error
    from sklearn.metrics import mean_absolute_error
    from math import log2

    return joblib, log2, mean_absolute_error, mean_squared_error, np, plt


@app.cell
def _(np):
    # Data load
    x_test = np.load("processed_data/x_test.npy")
    y_test = np.load("processed_data/y_test.npy")
    y_test_sorted = np.load("processed_data/y_test_sorted.npy")

    window_size = 4 * 24 * 7

    print(x_test.shape)
    print(y_test.shape)
    return window_size, x_test, y_test


@app.cell
def _(joblib, log2, mean_absolute_error, mean_squared_error, np):
    def rescale(y, robust_scaler):
        epsilon = 1.0
        y = 10 ** y - epsilon
        y = robust_scaler.inverse_transform(y.reshape(-1, 1))
        y = y.reshape(1, -1)
        return y

    def evaluation_prediction_based(prediction, y_test_input, x_test_input, result_show=True):
        pred_rank = np.argsort(-prediction, axis=0)
        true_rank = y_test_input
        wrmae = []
        rmae = []
        mae_list = []
        mse_list = []
        for _i in range(0, prediction.shape[1], 1):
            y_pred = pred_rank[:, _i]
            y_true = true_rank[:, _i]  # Ranking MAE
            pos_true = {v: j for j, v in enumerate(y_true)}
            pos_pred = {v: j for j, v in enumerate(y_pred)}
            abs_diffs = [abs(pos_true[v] - pos_pred[v]) for v in pos_true]
            weighted_abs_diffs = [abs_diffs[j] * (1 / log2(pos_true[v] + 2)) for j, v in enumerate(pos_true)]
            rmae_score = np.mean(abs_diffs)
            wrmae_score = np.mean(weighted_abs_diffs)
            rmae.append(rmae_score)
            wrmae.append(wrmae_score)
        for _i in range(0, prediction.shape[0], 1):
            y_true = x_test_input[_i, :]
            y_pred = prediction[_i]
            robust_scaler = joblib.load('scaler/general/' + str(_i) + '_robust_scaler.pkl')
            y_true_scaled = rescale(y_true, robust_scaler)
            y_pred_scaled = rescale(y_pred, robust_scaler)
            mae = mean_absolute_error(y_true_scaled, y_pred_scaled)
            mae_list.append(mae)
            mse = mean_squared_error(y_true_scaled, y_pred_scaled)  # MAE
            mse_list.append(mse)
        if result_show == True:
            print('Ranking MAE:', sum(rmae) / len(rmae))
            print('Weighted Ranking MAE:', sum(wrmae) / len(wrmae))
            print('Average of MAE:', sum(mae_list) / len(mae_list))
            print('Average of MSE:', sum(mse_list) / len(mse_list))
        return (pred_rank, sum(rmae) / len(rmae), sum(wrmae) / len(wrmae))

    def evaluation_ranking_based(prediction_rank, y_test_input, x_test_input, result_show=True):
        wrmae = []
        rmae = []
        for _i in range(0, prediction_rank.shape[1], 1):
            y_pred = prediction_rank[:, _i]
            y_true = y_test_input[:, _i]
            pos_true = {v: j for j, v in enumerate(y_true)}
            pos_pred = {v: j for j, v in enumerate(y_pred)}
            abs_diffs = [abs(pos_true[v] - pos_pred[v]) for v in pos_true]
            weighted_abs_diffs = [abs_diffs[j] * (1 / log2(pos_true[v] + 2)) for j, v in enumerate(pos_true)]
            rmae_score = np.mean(abs_diffs)
            wrmae_score = np.mean(weighted_abs_diffs)
            rmae.append(rmae_score)
            wrmae.append(wrmae_score)
        if result_show == True:
            print('Ranking MAE:', sum(rmae) / len(rmae))
            print('Weighted Ranking MAE:', sum(wrmae) / len(wrmae))
            print('Average of MAE: - ')
            print('Average of MSE: - ')
        return (prediction_rank, sum(rmae) / len(rmae), sum(wrmae) / len(wrmae))

    return evaluation_prediction_based, evaluation_ranking_based


@app.cell
def _(plt, window_size):
    def prediction_show(pred, true):
        _i = 1
        plt.rcParams.update({'font.size': 10 * _i, 'axes.labelsize': 10 * _i, 'xtick.labelsize': 10 * _i, 'ytick.labelsize': 10 * _i, 'legend.fontsize': 10 * _i, 'axes.titlesize': 12 * _i})
        x_max = 50
        y_class = 0
        true = true[:, window_size:]
        fig, axes = plt.subplots(5, 2, figsize=(24, 12))
        axes = axes.ravel()
        for _i, ax in enumerate(axes):
            ax.plot(true[_i, 300:300 + x_max], label='true')
            ax.plot(pred[_i, 300:300 + x_max], label='pred')
            ax.grid(True)
            ax.set_title(f'Class {_i + 1}')
            ax.set_ylim(0, 10)
            ax.legend()

    return (prediction_show,)


@app.cell
def _(evaluation_ranking_based, np, window_size, x_test, y_test):
    # XGBRanker
    print("xgbranker")
    prediction_xgbranker = np.load("results/xgbranker_out.npy")
    _, xgbranker_rmae, xgbranker_wrmae = evaluation_ranking_based(prediction_xgbranker, y_test[:, window_size:], x_test[:, window_size:])
    return prediction_xgbranker, xgbranker_rmae, xgbranker_wrmae


@app.cell
def _(evaluation_ranking_based, np, window_size, x_test, y_test):
    # Simple XGBRanker
    print("xgbranker simple")
    prediction_xgbranker_simple = np.load("results/xgbranker_simple_out.npy")
    _, _, _ = evaluation_ranking_based(prediction_xgbranker_simple, y_test[:, window_size:], x_test[:, window_size:])
    return (prediction_xgbranker_simple,)


@app.cell
def _(evaluation_prediction_based, np, window_size, x_test, y_test):
    # Simple LSTM model
    print("lstm")
    prediction_simplelstm = np.load("results/simple_lstm_out.npy")
    prediction_rank_simplelstm, lstm_rmae, lstm_wrmae = evaluation_prediction_based(prediction_simplelstm, y_test[:, window_size:], x_test[:, window_size:])
    return (
        lstm_rmae,
        lstm_wrmae,
        prediction_rank_simplelstm,
        prediction_simplelstm,
    )


@app.cell
def _(evaluation_prediction_based, np, window_size, x_test, y_test):
    # MA
    print("ma")
    prediction_ma = np.load("results/ma_out.npy")
    prediction_rank_ma, _, _ = evaluation_prediction_based(prediction_ma, y_test[:, window_size:], x_test[:, window_size:])
    return (prediction_rank_ma,)


@app.cell
def _(evaluation_prediction_based, np, window_size, x_test, y_test):
    # LR
    print("lr")
    prediction_lr = np.load("results/lr_out.npy")
    prediction_rank_lr, _, _ = evaluation_prediction_based(prediction_lr, y_test[:, window_size:], x_test[:, window_size:])
    return (prediction_rank_lr,)


@app.cell
def _(lstm_rmae, lstm_wrmae, xgbranker_rmae, xgbranker_wrmae):
    # Evaluation
    print("Percentage")
    print("LSTM")
    rmae_diff = (lstm_rmae - xgbranker_rmae) / lstm_rmae * 100
    wrmae_diff = (lstm_wrmae - xgbranker_wrmae) / lstm_wrmae * 100
    print("RMAE diff:", rmae_diff)
    print("WRMAE diff:", wrmae_diff)
    return


@app.cell
def _(
    evaluation_prediction_based,
    evaluation_ranking_based,
    prediction_simplelstm,
    prediction_xgbranker,
    window_size,
    x_test,
    y_test,
):
    #interval = 4 * 24 * 30
    period = 23

    interval = int((y_test.shape[1] - window_size) / period)
    print("Interval :", interval)
    diff_rmae_list = []
    diff_wrmae_list = []
    for _i in range(0, prediction_xgbranker.shape[1], interval):
        month_prediction_xgbranker = prediction_xgbranker[:, _i:_i + interval]
        month_prediction_simplelstm = prediction_simplelstm[:, _i:_i + interval]
        y_test_input = y_test[:, window_size + _i:window_size + _i + interval]
        x_test_input = x_test[:, window_size + _i:window_size + _i + interval]
        _, xgbranker_rmae_1, xgbranker_wrmae_1 = evaluation_ranking_based(month_prediction_xgbranker, y_test_input, x_test_input, False)
        _, lstm_rmae_1, lstm_wrmae_1 = evaluation_prediction_based(month_prediction_simplelstm, y_test_input, x_test_input, False)
        diff_rmae = float((lstm_rmae_1 - xgbranker_rmae_1) / lstm_rmae_1 * 100)
        diff_wrmae = float((lstm_wrmae_1 - xgbranker_wrmae_1) / lstm_wrmae_1 * 100)
        diff_rmae_list.append(diff_rmae)
        diff_wrmae_list.append(diff_wrmae)
    count_rmae = 0
    count_wrmae = 0
    for _i in range(0, len(diff_rmae_list), 1):
        if diff_rmae_list[_i] > 0:
            count_rmae = count_rmae + 1
        if diff_wrmae_list[_i] > 0:
            count_wrmae = count_wrmae + 1
    print('Temporal Consistency RMAE', count_rmae, '/', len(diff_rmae_list))
    print('Temporal Consistency WRMAE', count_wrmae, '/', len(diff_wrmae_list))
    print('Temporal Consistency RMAE(%)', count_rmae / len(diff_rmae_list) * 100)
    print('Temporal Consistency WRMAE(%)', count_wrmae / len(diff_wrmae_list) * 100)
    return diff_rmae_list, diff_wrmae_list, period


@app.cell
def _(diff_rmae_list, diff_wrmae_list, np, period, plt):
    rmae_improvements = diff_rmae_list
    weighted_improvements = diff_wrmae_list
    _i = 2
    plt.rcParams.update({'font.size': 10 * _i, 'axes.labelsize': 10 * _i, 'xtick.labelsize': 10 * _i, 'ytick.labelsize': 10 * _i, 'legend.fontsize': 10 * _i, 'axes.titlesize': 12 * _i})
    periods = range(1, period+2)

    plt.figure(figsize=(12, 6))
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.plot(periods, rmae_improvements, marker='o', linewidth=2, markersize=6, label='Ranking MAE', color='#2E86AB', markerfacecolor='white', markeredgewidth=2)
    plt.plot(periods, weighted_improvements, marker='s', linewidth=2, markersize=6, label='Weighted Ranking MAE', color='#A23B72', markerfacecolor='white', markeredgewidth=2)
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1.5, label='Baseline (LSTM)')
    plt.axhline(y=np.median(np.array(diff_rmae_list)), color='#2E86AB', linestyle='--', linewidth=1.5, alpha=0.6, label=f'Ranking MAE Median: {np.median(np.array(diff_rmae_list)):.2f}%')
    plt.axhline(y=np.median(np.array(diff_wrmae_list)), color='#A23B72', linestyle='--', linewidth=1.5, alpha=0.6, label=f'Weighted Ranking MAE Median: {np.median(np.array(diff_wrmae_list)):.2f}%')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.axhspan(-40, 0, alpha=0.05, color='red')
    plt.axhspan(0, 40, alpha=0.05, color='green')
    plt.xlabel('Time Period')
    plt.ylabel('Improvement over \n traffic prediciton based LSTM (%)')
    plt.legend(loc='lower left', framealpha=0.9)
    plt.xlim(0.5, period+1+0.5)
    plt.xticks(range(1, period+1, 2))
    plt.ylim(-28, 25)
    plt.tight_layout()  # 1, 3, 5, ...

    plt.savefig('./fig/val.png', dpi=300)
    return


@app.cell
def _(prediction_show, prediction_xgbranker_simple, y_test):
    # XGBRanker Simple
    prediction_show(prediction_xgbranker_simple, y_test)
    return


@app.cell
def _(prediction_show, prediction_xgbranker, y_test):
    # XGBRanker
    prediction_show(prediction_xgbranker, y_test)
    return


@app.cell
def _(prediction_rank_ma, prediction_show, y_test):
    # Moving Average
    prediction_show(prediction_rank_ma, y_test)
    return


@app.cell
def _(prediction_rank_lr, prediction_show, y_test):
    # Liner Regression
    prediction_show(prediction_rank_lr, y_test)
    return


@app.cell
def _(prediction_rank_simplelstm, prediction_show, y_test):
    # LSTM
    prediction_show(prediction_rank_simplelstm, y_test)
    return


if __name__ == "__main__":
    app.run()
