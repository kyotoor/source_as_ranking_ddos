import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _():
    import numpy as np
    import pickle
    import pandas as pd
    import joblib
    import os
    from sklearn.linear_model import LinearRegression

    return LinearRegression, joblib, np, os


@app.cell
def _():
    window_size = 4 * 24 * 7
    prediction_window_size_lr= 4 * 24 * 7
    val_rate = 0.2
    return prediction_window_size_lr, val_rate, window_size


@app.cell
def _(np):
    # Data load
    x_train = np.load("processed_data/x_train.npy")
    y_train = np.load("processed_data/y_train.npy")
    x_test = np.load("processed_data/x_test.npy")
    y_test = np.load("processed_data/y_test.npy")
    return x_test, x_train


@app.cell
def _(os):
    folder_path = './models/linear_regression'
    os.makedirs(folder_path, exist_ok = True)
    return


@app.cell
def _(x_test, x_train):
    print(x_train.shape, x_test.shape)
    return


@app.cell
def _(
    LinearRegression,
    joblib,
    np,
    prediction_window_size_lr,
    val_rate,
    window_size,
    x_train,
):
    # Model Liner Regression
    lr_window = prediction_window_size_lr

    n_samples, n_time = x_train.shape
    prediction = np.zeros((n_samples, n_time - window_size))

    for i in range(0, n_samples, 1):
        X = []
        Y = []
        for j in range(0, n_time - window_size, 1):
            window = x_train[i, j + window_size - lr_window:j + window_size]

            X.append(window)
            Y.append(x_train[i, j + window_size])

        X = np.array(X)[:-int(val_rate * len(X))]
        Y = np.array(Y)[:-int(val_rate * len(Y))]

        model = LinearRegression()
        model.fit(X, Y)

        joblib.dump(model, "./models/linear_regression/" + str(i) + "_lr_model.pkl")
    return


if __name__ == "__main__":
    app.run()
