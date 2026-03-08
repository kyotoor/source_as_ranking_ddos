import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _():
    import numpy as np
    import pickle
    import time
    import joblib
    import torch
    import torch.nn as nn
    import xgboost as xgb
    from statsmodels.tsa.seasonal import STL
    import pandas as pd

    return STL, joblib, nn, np, pd, time, torch, xgb


@app.cell
def _(np):
    x_test = np.load("./processed_data/x_test.npy")
    print(x_test.shape)
    return (x_test,)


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
    return (
        batch_size_lstm,
        prediction_window_size_lr,
        prediction_window_size_ma,
        tau,
        window_size,
    )


@app.cell
def _(x_test):
    iteration = 100
    n_samples, n_time = x_test.shape
    return iteration, n_samples


@app.cell
def _(
    iteration,
    n_samples,
    np,
    prediction_window_size_ma,
    time,
    window_size,
    x_test,
):
    # Moving Average
    _lr_window_size = prediction_window_size_ma
    _time_total = 0
    for _j in range(0, iteration, 1):
        _values = np.zeros(n_samples)
        for _i in range(0, n_samples, 1):
            _time_start = time.time()
            value = np.mean(x_test[_i, _j + window_size - _lr_window_size:_j + window_size])
            _values[_i] = value
            _time_end = time.time()
            _time_total = _time_total + (_time_end - _time_start)
        _time_start = time.time()
        _pred = np.argsort(-_values)
        _time_end = time.time()
        _time_total = _time_total + (_time_end - _time_start)
    _ave_time = _time_total / iteration
    print("Moving Average")
    print(_ave_time * 1000, 'ms')
    return


@app.cell
def _(
    iteration,
    joblib,
    n_samples,
    np,
    prediction_window_size_lr,
    time,
    window_size,
    x_test,
):
    # Linear Regression
    _lr_window_size = prediction_window_size_lr
    _time_total = 0
    for _j in range(0, iteration, 1):
        _values = np.zeros(n_samples)
        for _i in range(0, n_samples, 1):
            _model = joblib.load('./models/linear_regression/' + str(_i) + '_lr_model.pkl')
            _time_start = time.time()
            input_data = x_test[_i, _j + window_size - _lr_window_size:_j + window_size].reshape(1, -1)
            y_pred = _model.predict(input_data)
            _values[_i] = y_pred[0]
            _time_end = time.time()
            _time_total = _time_total + (_time_end - _time_start)
        _time_start = time.time()
        _pred = np.argsort(-_values)
        _time_end = time.time()
        _time_total = _time_total + (_time_end - _time_start)
    _ave_time = _time_total / iteration
    print("Linear Regression")
    print(_ave_time * 1000, 'ms')
    return


@app.cell
def _(
    batch_size_lstm,
    iteration,
    n_samples,
    nn,
    np,
    time,
    torch,
    window_size,
    x_test,
):
    # Simple LSTM
    batch_size = batch_size_lstm
    model_path = './models/simple_lstm_models/'
    _time_total = 0

    class LSTMModel(nn.Module):

        def __init__(self, input_size=1, hidden_size=50, output_size=1):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, output_size)

        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out
    for _j in range(0, iteration, 1):
        _values = np.zeros(n_samples)
        for _i in range(0, n_samples, 1):
            _model = LSTMModel()
            state_dict = torch.load(model_path + str(_i) + '_lstm_model.pt', map_location=torch.device('cpu'))
            _model.load_state_dict(state_dict)
            _model.eval()
            _time_start = time.time()
            test_x_lstm = []
            test_x_lstm.append(x_test[_i, _j:_j + window_size])
            test_x_lstm = np.array(test_x_lstm)
            test_x_lstm = torch.tensor(test_x_lstm, dtype=torch.float32).unsqueeze(-1)
            _pred = _model(test_x_lstm)
            _values[_i] = _pred[0]
            _time_end = time.time()
            _time_total = _time_total + (_time_end - _time_start)
        _time_start = time.time()
        _pred = np.argsort(-_values)
        _time_end = time.time()
        _time_total = _time_total + (_time_end - _time_start)
    _ave_time = _time_total / iteration
    print("LSTM")
    print(_ave_time * 1000, 'ms')
    return


@app.cell
def _(iteration, n_samples, np, tau, time, window_size, x_test, xgb):
    # Simple XGBRanker
    _l = 4 * 24

    def _changing_rate(data):
        if data[-1] <= 1e-10 or data[-2] <= 1e-10:
            _changing_rate = 0.0
        else:
            _changing_rate = data[-1] / data[-2] - 1.0
        if _changing_rate >= 2 * tau:
            _v = np.array([0, 0, 0, 0, 1])
        elif _changing_rate >= 1 * tau:
            _v = np.array([0, 0, 0, 1, 0])
        elif _changing_rate >= -1 * tau:
            _v = np.array([0, 0, 1, 0, 0])
        elif _changing_rate >= -2 * tau:
            _v = np.array([0, 1, 0, 0, 0])
        else:
            _v = np.array([1, 0, 0, 0, 0])
        return _v
    _loaded_ranker = xgb.XGBRanker()
    _loaded_ranker.load_model('./models/xgbranker_simple/xgbranker_simple_model.json')
    _time_total = 0
    for _j in range(0, iteration, 1):
        for _i in range(n_samples):
            _time_start = time.time()
            _original = x_test[_i, _j:_j + window_size]
            _avg = np.mean(_original)
            _med = np.median(_original)
            _min_value = np.min(_original)
            _max_value = np.max(_original)
            _std_value = np.std(_original)
            _last_value = _original[-_l:]
            _rate_value = _changing_rate(_original)
            _v = np.concatenate((np.array((_avg, _med, _min_value, _max_value, _std_value)), _rate_value))
            _v = np.concatenate((_v, _last_value))
            _v_reshaped = np.zeros((n_samples, _v.shape[0]))
            _v_reshaped[:, :] = _v
            _score = _loaded_ranker.predict(_v_reshaped)
            _pred = np.argsort(-_score)
            _time_end = time.time()
            _time_total = _time_total + (_time_end - _time_start)
    _ave_time = _time_total / iteration
    print("Simple XBGBRanker")
    print(_ave_time * 1000, 'ms')
    return


@app.cell
def _(STL, iteration, n_samples, np, pd, tau, time, x_test, xgb):
    # XGBRanker
    _l = 4 * 24
    l_stl = 4 * 24 * 7

    def _changing_rate(data):
        if data[-1] <= 1e-10 or data[-2] <= 1e-10:
            _changing_rate = 0.0
        else:
            _changing_rate = data[-1] / data[-2] - 1.0
        if _changing_rate >= 2 * tau:
            _v = np.array([0, 0, 0, 0, 1])
        elif _changing_rate >= 1 * tau:
            _v = np.array([0, 0, 0, 1, 0])
        elif _changing_rate >= -1 * tau:
            _v = np.array([0, 0, 1, 0, 0])
        elif _changing_rate >= -2 * tau:
            _v = np.array([0, 1, 0, 0, 0])
        else:
            _v = np.array([1, 0, 0, 0, 0])
        return _v

    _loaded_ranker = xgb.XGBRanker()
    _loaded_ranker.load_model('./models/xgbranker/xgbranker_model.json')
    _time_total = 0

    for _j in range(0, iteration, 1):
        for _i in range(n_samples):
            _time_start = time.time()
            _original = x_test[_i, _j:_j + _l]
            _avg = np.mean(_original)
            _med = np.median(_original)
            _min_value = np.min(_original)
            _max_value = np.max(_original)
            _std_value = np.std(_original)
            _last_value = _original[-_l:]
            _rate_value = _changing_rate(_original)
            _v = np.concatenate((np.array((_avg, _med, _min_value, _max_value, _std_value)), _rate_value))
            _v = np.concatenate((_v, _last_value))
            df = pd.DataFrame(x_test[_i, _j:_j + l_stl])
            decomposition = STL(df, period=4 * 12).fit()
            season = decomposition.seasonal.to_numpy()
            trend = decomposition.trend.to_numpy()
            _avg = np.mean(season)
            _med = np.median(season)
            _min_value = np.min(season)
            _max_value = np.max(season)
            _std_value = np.std(season)
            _last_value = season[-1]
            _rate_value = _changing_rate(season)
            v_s = np.concatenate((np.array((_avg, _med, _min_value, _max_value, _std_value, _last_value)), _rate_value))
            _avg = np.mean(trend)  # Seaonal
            _med = np.median(trend)
            _min_value = np.min(trend)
            _max_value = np.max(trend)
            _std_value = np.std(trend)
            _last_value = trend[-1]
            _rate_value = _changing_rate(trend)
            v_t = np.concatenate((np.array((_avg, _med, _min_value, _max_value, _std_value, _last_value)), _rate_value))
            v_out = np.concatenate((_v, v_s, v_t))
            _v_reshaped = np.zeros((n_samples, v_out.shape[0]))
            _v_reshaped[:, :] = v_out  # Trend
            _score = _loaded_ranker.predict(_v_reshaped)
            _pred = np.argsort(-_score)
            _time_end = time.time()
            _time_total = _time_total + (_time_end - _time_start)
    _ave_time = _time_total / iteration
    print("XBGBRanker")
    print(_ave_time * 1000, 'ms')
    return


if __name__ == "__main__":
    app.run()
