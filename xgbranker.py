import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _():
    import numpy as np
    import pickle
    import pandas as pd
    import xgboost as xgb
    import os
    from xgboost.callback import EarlyStopping

    return EarlyStopping, np, os, xgb


@app.cell
def _():
    val_rate = 0.2
    window_size = 4 * 24 * 7
    prediction_window_size_xgbranker = 4 * 24 * 7
    stl_window = 4 * 12
    tau = 1.0
    random_seed = 42
    return random_seed, tau, val_rate, window_size


@app.cell
def _(np):
    # Data load
    x_train_raw = np.load("./processed_data/x_train.npy")
    y_train_raw = np.load("./processed_data/y_train.npy")
    y_train_sorted_raw = np.load("./processed_data/y_train_sorted.npy")

    x_test = np.load("./processed_data/x_test.npy")
    y_test = np.load("./processed_data/y_test.npy")
    y_test_sorted = np.load("./processed_data/y_test_sorted.npy")
    return (
        x_test,
        x_train_raw,
        y_test,
        y_test_sorted,
        y_train_raw,
        y_train_sorted_raw,
    )


@app.cell
def _(os):
    folder_path = './models/xgbranker/'
    os.makedirs(folder_path, exist_ok = True)
    return


@app.cell
def _(val_rate, x_test, x_train_raw):
    num_class = x_train_raw.shape[0]
    length_train_raw = x_train_raw.shape[1]
    length_test = x_test.shape[1]
    length_val = int(length_train_raw * val_rate)
    length_train = length_train_raw - length_val
    return length_test, length_train, length_val, num_class


@app.cell
def _(
    length_test,
    length_train,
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

    print("Train size :", length_train,  "\nValidation size :", length_val,  "\nTest size :", length_test)
    return x_train, x_val, y_train_sorted, y_val_sorted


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
    changing_rate,
    length_test,
    length_train,
    length_val,
    np,
    num_class,
    window_size,
    x_test,
    x_train,
    x_val,
):
    # Feature calculation
    l = 4 * 24
    features_size = 10 + l

    def feature_engineering(data):
        num_data = data.shape[0]
        x = np.zeros((num_data - window_size, features_size))
        for j in range(window_size, num_data, 1):
            original = data[j - l:j]
            avg = np.mean(original)  # Original data
            med = np.median(original)
            min_value = np.min(original)
            max_value = np.max(original)
            std_value = np.std(original)
            last_value = original[-l:]
            rate_value = changing_rate(original)
            v = np.concatenate((np.array((avg, med, min_value, max_value, std_value)), rate_value))
            v = np.concatenate((v, last_value))
            x[j - window_size] = v
        return x
    original_features_train = np.zeros((num_class, length_train - window_size, features_size))
    for _i in range(0, num_class, 1):
        feature = feature_engineering(x_train[_i])
        original_features_train[_i] = feature
    print(original_features_train.shape)
    original_features_val = np.zeros((num_class, length_val - window_size, features_size))
    for _i in range(0, num_class, 1):
        feature = feature_engineering(x_val[_i])
        original_features_val[_i] = feature
    print(original_features_val.shape)
    original_features_test = np.zeros((num_class, length_test - window_size, features_size))
    for _i in range(0, num_class, 1):
        feature = feature_engineering(x_test[_i])
        original_features_test[_i] = feature
    print(original_features_test.shape)
    return (
        original_features_test,
        original_features_train,
        original_features_val,
    )


@app.cell
def _(np):
    stl_features_train = np.load("./xgbranker/features_train.npy")
    stl_features_val = np.load("./xgbranker/features_val.npy")
    stl_features_test = np.load("./xgbranker/features_test.npy")
    return stl_features_test, stl_features_train, stl_features_val


@app.cell
def _(stl_features_test, stl_features_train, stl_features_val):
    def features_shape(data):
        return_data = data[:, :, 11:]
        print(return_data.shape)
        return return_data
    stl_features_train_1 = features_shape(stl_features_train)
    stl_features_val_1 = features_shape(stl_features_val)
    stl_features_test_1 = features_shape(stl_features_test)
    return stl_features_test_1, stl_features_train_1, stl_features_val_1


@app.cell
def _(
    np,
    original_features_test,
    original_features_train,
    original_features_val,
    stl_features_test_1,
    stl_features_train_1,
    stl_features_val_1,
):
    features_train = np.concatenate((original_features_train, stl_features_train_1), axis=2)
    features_val = np.concatenate((original_features_val, stl_features_val_1), axis=2)
    features_test = np.concatenate((original_features_test, stl_features_test_1), axis=2)
    print(features_train.shape)
    print(features_val.shape)
    print(features_test.shape)
    return features_test, features_train, features_val


@app.cell
def _(features_train):
    features_size_1 = features_train.shape[2]
    return (features_size_1,)


@app.cell
def _(
    features_size_1,
    features_test,
    features_train,
    features_val,
    length_test,
    length_train,
    length_val,
    np,
    num_class,
    window_size,
    y_test_sorted,
    y_train_sorted,
    y_val_sorted,
):
    x_train_np = features_train
    x_val_np = features_val
    x_test_np = features_test
    y_train_np = -y_train_sorted[:, window_size:] + 9
    y_val_np = -y_val_sorted[:, window_size:] + 9
    y_test_np = -y_test_sorted[:, window_size:] + 9
    x_train_np_reshaped = np.zeros((num_class * (length_train - window_size), features_size_1))
    x_val_np_reshaped = np.zeros((num_class * (length_val - window_size), features_size_1))
    x_test_np_reshaped = np.zeros((num_class * (length_test - window_size), features_size_1))
    for _i in range(0, length_train - window_size, 1):
        element = x_train_np[:, _i, :]
        x_train_np_reshaped[_i * 10:_i * 10 + 10, :] = element
    for _i in range(0, length_val - window_size, 1):
        element = x_val_np[:, _i, :]
        x_val_np_reshaped[_i * 10:_i * 10 + 10, :] = element
    for _i in range(0, length_test - window_size, 1):
        element = x_test_np[:, _i, :]
        x_test_np_reshaped[_i * 10:_i * 10 + 10, :] = element
    y_train_np = y_train_np.T.reshape((10 * (length_train - window_size),))
    y_val_np = y_val_np.T.reshape((10 * (length_val - window_size),))
    y_test_np = y_test_np.T.reshape((10 * (length_test - window_size),))
    group_train = np.full((length_train - window_size,), 10)
    group_val = np.full((length_val - window_size,), 10)
    group_test = np.full((length_test - window_size,), 10)
    print(x_train_np_reshaped.shape)
    print(y_train_np.shape)
    print(group_train.shape)
    print(x_val_np_reshaped.shape)
    print(y_val_np.shape)
    print(group_val.shape)
    print(x_test_np_reshaped.shape)
    print(y_test_np.shape)
    print(group_test.shape)
    np.save('./models/xgbranker/x_test_np_reshaped.npy', x_test_np_reshaped)
    np.save('./models/xgbranker/y_test_np.npy', y_test_np)
    np.save('./models/xgbranker/group_test.npy', group_test)
    return (
        group_test,
        group_train,
        group_val,
        x_test_np_reshaped,
        x_train_np_reshaped,
        x_val_np_reshaped,
        y_test_np,
        y_train_np,
        y_val_np,
    )


@app.cell
def _(
    group_test,
    group_train,
    group_val,
    x_test_np_reshaped,
    x_train_np_reshaped,
    x_val_np_reshaped,
    xgb,
    y_test_np,
    y_train_np,
    y_val_np,
):
    train_dmatrix = xgb.DMatrix(x_train_np_reshaped, y_train_np)
    val_dmatrix = xgb.DMatrix(x_val_np_reshaped, y_val_np)
    test_dmatrix = xgb.DMatrix(x_test_np_reshaped, y_test_np)

    train_dmatrix.set_group(group_train)
    val_dmatrix.set_group(group_val)
    test_dmatrix.set_group(group_test)

    test_dmatrix.save_binary("./models/xgbranker/test_dmatrix.buffer")
    return test_dmatrix, train_dmatrix, val_dmatrix


@app.cell
def _(EarlyStopping, random_seed, train_dmatrix, val_dmatrix, xgb):
    final_params = {
        'objective': 'rank:pairwise',
        'eval_metric': ['ndcg@5', 'rmse'],
        'seed': random_seed,
        'tree_method': 'hist',
        'learning_rate': 0.1,
    }

    callback = EarlyStopping(
        rounds = 10,
        min_delta = 1e-10
    )

    ranker = xgb.train(
        params = final_params,
        dtrain = train_dmatrix,
        num_boost_round = 1000,
        evals = [(val_dmatrix, 'eval')],
        callbacks = [callback],
        verbose_eval = False
    )

    best_iteration = ranker.best_iteration
    return best_iteration, ranker


@app.cell
def _(ranker):
    ranker.save_model("./models/xgbranker/xgbranker_model.json")
    return


@app.cell
def _(
    best_iteration,
    group_test,
    length_test,
    np,
    ranker,
    test_dmatrix,
    window_size,
):
    pred = np.zeros((10, length_test - window_size), 'int8')
    scores = ranker.predict(test_dmatrix, iteration_range=(0, best_iteration + 1))
    for _i, g in enumerate(group_test):
        start = sum(group_test[:_i])
        end = start + g
        pred[:, _i] = np.argsort(-scores[start:end])
        if _i == 10:
            break
    return (pred,)


@app.cell
def _(pred):
    print(pred[:, :10])
    return


@app.cell
def _(y_test):
    print(y_test[:, :10])
    return


if __name__ == "__main__":
    app.run()
