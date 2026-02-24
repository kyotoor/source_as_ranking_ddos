import marimo

__generated_with = "0.19.11"
app = marimo.App(width="medium")


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import pickle
    import pandas as pd
    import joblib
    import os

    return np, pickle, plt


@app.cell
def _(pickle):
    with open('cloudflare_data/2516/values_list_layer7_ddos.pkl', 'rb') as _file:
        sample = pickle.load(_file)

    length = len(sample)
    print('The size of timeseries data :', length)
    return (length,)


@app.cell
def _(length, np, pickle):
    asn_list = ["2516", "17676", "9318", "3786", "4788", "4800", "55836", "55410", "45820", "18403"]

    data = np.zeros((len(asn_list), length))

    for i in range(0, len(asn_list), 1):
        dic_name = 'cloudflare_data/' + str(asn_list[i]) + '/'
        with open(dic_name + '/values_list_layer7_ddos.pkl', 'rb') as file:
            values_list_ddos = pickle.load(file)
        data[i, :] = values_list_ddos

    with open(dic_name + '/timestamps_list_layer7_ddos.pkl', 'rb') as file:
        timestamps_list_ddos = pickle.load(file)
    return (asn_list,)


@app.cell
def _(np):
    # Data load
    x_train = np.load("processed_data/x_train.npy")
    y_train = np.load("processed_data/y_train.npy")
    x_test = np.load("processed_data/x_test.npy")
    y_test = np.load("processed_data/y_test.npy")

    print(x_train.shape, x_test.shape)


    return (x_train,)


@app.cell
def _(asn_list, np, plt, x_train):
    # data plot whole
    plt.figure(figsize=(24, 6))
    x_axis = 100
    _x = np.arange(x_axis)
    for _i in range(0, len(asn_list), 1):
        plt.plot(_x, x_train[_i, :x_axis], label='AS' + str(asn_list[_i]))
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.ylim(-0.5, 1.0)
    plt.grid(True)
    plt.legend()
    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
