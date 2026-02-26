import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import pickle
    import pandas as pd
    from datetime import datetime
    import os
    import joblib
    import xgboost as xgb
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset, random_split
    from sklearn.linear_model import LinearRegression

    return DataLoader, TensorDataset, joblib, nn, np, os, plt, torch, xgb


@app.cell
def _():
    val_rate = 0.2

    window_size = 4 * 24 * 7
    prediction_window_size_xgbranker = 4 * 24 * 7
    prediction_window_size_lstm = 4 * 24 * 7
    prediction_window_size_ma = 4 * 24 * 7
    prediction_window_size_lr = 4 * 24 * 7

    batch_size_lstm = 64
    batch_size_patchtst = 64

    stl_window = 4 * 12
    tau = 1.0

    random_seed = 42
    return prediction_window_size_lr, prediction_window_size_ma, window_size


@app.cell
def _(TensorDataset, torch):
    # Check that it is possible to use GPU
    print("MPS available:", torch.backends.mps.is_available())
    print("MPS built:", torch.backends.mps.is_built())

    torch.mps.empty_cache()
    torch.serialization.add_safe_globals([TensorDataset])
    return


@app.cell
def _(np):
    # Data load
    x_train = np.load("processed_data/x_train.npy")
    y_train = np.load("processed_data/y_train.npy")
    x_test = np.load("processed_data/x_test.npy")
    y_test = np.load("processed_data/y_test.npy")
    return (x_test,)


@app.cell
def _(os):
    folder_path = './results/'
    os.makedirs(folder_path, exist_ok = True)
    return


@app.cell
def _(plt):
    def prediction_show(pred, true):
        x_max = 1020
        y_class = 0
        fig, axes = plt.subplots(5, 2, figsize=(24, 12))
        axes = axes.ravel()
        for _i, ax in enumerate(axes):
            ax.plot(true[_i, 1000:x_max], label='true')
            ax.plot(pred[_i, 1000:x_max], label='pred')
            ax.grid(True)
            ax.set_title(f'Class {_i + 1}')
            ax.legend()
            ax.set_ylim(-1, 1)

    return (prediction_show,)


@app.cell
def _(DataLoader, nn, np, torch, window_size, x_test):
    # LSTM
    device = torch.device('mps')
    batch_size = 64
    lstm_data_path = './processed_data/simple_lstm_data/'
    model_path = './models/simple_lstm_models/'
    prediction_simplelstm = np.zeros((x_test.shape[0], x_test.shape[1] - window_size))
    print('Out Size : ', prediction_simplelstm.shape)

    class LSTMModel(nn.Module):

        def __init__(self, input_size=1, hidden_size=50, output_size=1):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, output_size)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out
    for _i in range(0, x_test.shape[0], 1):
        test_dataset = torch.load(lstm_data_path + str(_i) + '_test_dataset.pt', map_location=device)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        _model = LSTMModel().to(device)
        state_dict = torch.load(model_path + str(_i) + '_lstm_model.pt', map_location=device)
        _model.load_state_dict(state_dict)
        _model.eval()
        prediction_list = []
        prediction_tensors = []
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                preds = _model(X_batch.to(device))
                prediction_tensors.append(preds.cpu())
        prediction_combined = torch.cat(prediction_tensors, dim=0)  #prediction_np = np.zeros((x_test.shape[1] - window_size))
        prediction_np = prediction_combined.numpy().flatten()
        prediction_simplelstm[_i] = prediction_np
    np.save('results/simple_lstm_out.npy', prediction_simplelstm)  #prediction_simplelstm[i] = np.array(prediction_list).flatten()
    return (prediction_simplelstm,)


@app.cell
def _(np, prediction_window_size_ma, window_size, x_test):
    # Moving Average
    _lr_window_size = prediction_window_size_ma
    _n_samples, _n_time = x_test.shape
    prediction_ma = np.zeros((_n_samples, _n_time - window_size))
    for _i in range(0, _n_samples, 1):
        for _j in range(0, _n_time - window_size, 1):
            value = np.mean(x_test[_i, _j + window_size - _lr_window_size:_j + window_size])
            prediction_ma[_i, _j] = value
    np.save('./results/ma_out.npy', prediction_ma)
    return (prediction_ma,)


@app.cell
def _(joblib, np, prediction_window_size_lr, window_size, x_test):
    window_size_1 = window_size
    _lr_window_size = prediction_window_size_lr
    _n_samples, _n_time = x_test.shape
    prediction_lr = np.zeros((_n_samples, _n_time - window_size_1))
    for _i in range(_n_samples):
        _model = joblib.load('./models/linear_regression/' + str(_i) + '_lr_model.pkl')
        for _j in range(_n_time - window_size_1):
            input_data = x_test[_i, _j + window_size_1 - _lr_window_size:_j + window_size_1].reshape(1, -1)
            y_pred = _model.predict(input_data)
            prediction_lr[_i, _j] = y_pred.item()
    np.save('./results/lr_out.npy', prediction_lr)
    return prediction_lr, window_size_1


@app.cell
def _(np, window_size_1, x_test, xgb):
    _loaded_ranker = xgb.Booster()
    _loaded_ranker.load_model('./models/xgbranker_simple/xgbranker_simple_model.json')
    _best_iteration = _loaded_ranker.best_iteration
    _test_dmatrix = xgb.DMatrix('./models/xgbranker_simple/test_dmatrix.buffer')
    _group_test = np.load('./models/xgbranker_simple/group_test.npy')
    _length_test = x_test.shape[1]
    _pred = np.zeros((10, _length_test - window_size_1), 'int8')
    _scores = _loaded_ranker.predict(_test_dmatrix, iteration_range=(0, _best_iteration + 1))
    for _i, _g in enumerate(_group_test):
        _start = sum(_group_test[:_i])
        _end = _start + _g
        _pred[:, _i] = np.argsort(-_scores[_start:_end])
    np.save('./results/xgbranker_simple_out.npy', _pred)
    return


@app.cell
def _(np, window_size_1, x_test, xgb):
    _loaded_ranker = xgb.Booster()
    _loaded_ranker.load_model('./models/xgbranker/xgbranker_model.json')
    _best_iteration = _loaded_ranker.best_iteration
    _test_dmatrix = xgb.DMatrix('./models/xgbranker/test_dmatrix.buffer')
    _group_test = np.load('./models/xgbranker/group_test.npy')
    _length_test = x_test.shape[1]
    _pred = np.zeros((10, _length_test - window_size_1), 'int8')
    _scores = _loaded_ranker.predict(_test_dmatrix, iteration_range=(0, _best_iteration + 1))
    for _i, _g in enumerate(_group_test):
        _start = sum(_group_test[:_i])
        _end = _start + _g
        _pred[:, _i] = np.argsort(-_scores[_start:_end])
    np.save('./results/xgbranker_out.npy', _pred)
    return


@app.cell
def _(prediction_ma, prediction_show, window_size_1, x_test):
    print('Moving Average')
    prediction_show(prediction_ma, x_test[:, window_size_1:])
    return


@app.cell
def _(prediction_lr, prediction_show, window_size_1, x_test):
    print('Liner Regression')
    prediction_show(prediction_lr, x_test[:, window_size_1:])
    return


@app.cell
def _(prediction_show, prediction_simplelstm, window_size_1, x_test):
    print('Simple LSTM')
    prediction_show(prediction_simplelstm, x_test[:, window_size_1:])
    return


if __name__ == "__main__":
    app.run()
