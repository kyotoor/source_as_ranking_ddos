import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _():
    import pandas as pd
    import numpy as np
    import os
    from statsmodels.tsa.seasonal import STL

    return STL, np, os, pd


@app.cell
def _():
    # magic command not supported in marimo; please file an issue to add support
    # %run param.ipynb
    return


@app.cell
def _(np):
    # Data load
    x_train_raw = np.load("processed_data/x_train.npy")
    y_train_raw = np.load("processed_data/y_train.npy")
    y_train_sorted_raw = np.load("processed_data/y_train_sorted.npy")

    x_test = np.load("processed_data/x_test.npy")
    y_test = np.load("processed_data/y_test.npy")
    y_test_sorted = np.load("processed_data/y_test_sorted.npy")
    return x_test, x_train_raw, y_train_raw, y_train_sorted_raw


@app.cell
def _():
    val_rate = 0.2
    window_size = 4 * 24 * 7
    prediction_window_size_xgbranker = 4 * 24 * 7
    stl_window = 4 * 12
    tau = 1.0
    random_seed = 42
    return prediction_window_size_xgbranker, tau, val_rate, window_size


@app.cell
def _(os):
    os.makedirs("./xgbranker/", exist_ok = True)
    return


@app.cell
def _(val_rate, x_test, x_train_raw):
    num_class = x_train_raw.shape[0]
    length_train_raw = x_train_raw.shape[1]
    length_test = x_test.shape[1]
    length_val = int(length_train_raw * val_rate)
    length_train = length_train_raw - length_val
    return length_test, length_train, length_train_raw, length_val, num_class


@app.cell
def _(
    length_test,
    length_train,
    length_train_raw,
    length_val,
    x_train_raw,
    y_train_raw,
    y_train_sorted_raw,
):
    x_val = x_train_raw[:, -length_val:]
    y_val = y_train_raw[:, -length_val:]
    y_val_sorted = y_train_sorted_raw[:, -length_val:]

    x_train = x_train_raw[:, :-length_val]
    y_train = y_train_raw[:, :-length_val]
    y_train_sorted = y_train_sorted_raw[:, :-length_val]

    print("Train size :", length_train,  "\nValidation size :", length_val,  "\nTest size :", length_test, "\nTrain raw size :", length_train_raw)
    return x_train, x_val


@app.cell
def _(np, tau):
    def changing_rate(data):
        if data[-2] <= 1e-10:
            changing_rate = 0.
        else:
            changing_rate = data[-1] / data[-2] - 1.0 

        if changing_rate >= 2 * tau:
            v = np.array([0, 0, 0, 0, 1])
        elif changing_rate >= 1 * tau:
            v = np.array([0, 0, 0, 1, 0])
        elif changing_rate >= -1 * tau:
            v = np.array([0, 0, 1, 0, 0])
        elif changing_rate >= -2 * tau:
            v = np.array([0, 1, 0, 0, 0])
        else:
            v = np.array([1, 0, 0, 0, 0])

        return v

    return (changing_rate,)


@app.cell
def _(
    STL,
    changing_rate,
    length_test,
    length_train,
    length_train_raw,
    length_val,
    np,
    num_class,
    pd,
    prediction_window_size_xgbranker,
    window_size,
    x_test,
    x_train,
    x_train_raw,
    x_val,
):
    # Feature calculation
    features_size = 11 * 3

    def feature_engineering(data):
        num_data = data.shape[0]
        x = np.zeros((num_data - window_size, features_size))

        for j in range(window_size, num_data, 1):
            if j%1000 == 0: print(str(j), str(num_data))

            # Original data
            original = data[j-prediction_window_size_xgbranker:j]
            avg = np.mean(original)
            med = np.median(original)
            min_value = np.min(original)
            max_value = np.max(original)
            std_value = np.std(original)
            last_value = original[-1]
            rate_value = changing_rate(original)
            v = np.concatenate((np.array((avg, med, min_value, max_value, std_value, last_value)), rate_value))

            # STL
            df = pd.DataFrame(data[j-prediction_window_size_xgbranker:j])
            decomposition = STL(df, period = 4 * 12).fit()
            season = decomposition.seasonal.to_numpy()
            trend = decomposition.trend.to_numpy()

            # Seaonal
            avg = np.mean(season)
            med = np.median(season)
            min_value = np.min(season)
            max_value = np.max(season)
            std_value = np.std(season)
            last_value = season[-1]
            rate_value = changing_rate(season)
            v_s = np.concatenate((np.array((avg, med, min_value, max_value, std_value, last_value)), rate_value))

            # Trend
            avg = np.mean(trend)
            med = np.median(trend)
            min_value = np.min(trend)
            max_value = np.max(trend)
            std_value = np.std(trend)
            last_value = trend[-1]
            rate_value = changing_rate(trend)
            v_t = np.concatenate((np.array((avg, med, min_value, max_value, std_value, last_value)), rate_value))

            x[j - window_size] = np.concatenate((v, v_s, v_t))

        return x

    features_train = np.zeros((num_class, length_train - window_size, features_size))
    for i in range(0, num_class, 1):
        feature = feature_engineering(x_train[i])
        features_train[i] = feature

    print(features_train.shape)
    np.save("./xgbranker/features_train.npy", features_train)

    features_val = np.zeros((num_class, length_val - window_size, features_size))
    for i in range(0, num_class, 1):
        feature = feature_engineering(x_val[i])
        features_val[i] = feature

    print(features_val.shape)
    np.save("./xgbranker/features_val.npy", features_val)

    features_test = np.zeros((num_class, length_test - window_size, features_size))
    for i in range(0, num_class, 1):
        feature = feature_engineering(x_test[i])
        features_test[i] = feature

    print(features_test.shape)
    np.save("./xgbranker/features_test.npy", features_test)

    features_train_raw = np.zeros((num_class, length_train_raw - window_size, features_size))
    for i in range(0, num_class, 1):
        feature = feature_engineering(x_train_raw[i])
        features_train_raw[i] = feature

    print(features_train_raw.shape)
    np.save("./xgbranker/features_train_raw.npy", features_train_raw)
    return


if __name__ == "__main__":
    app.run()
