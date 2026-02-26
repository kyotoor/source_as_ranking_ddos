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
    import os
    from sklearn.preprocessing import RobustScaler

    return RobustScaler, joblib, np, os, pickle, plt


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
    return asn_list, data, timestamps_list_ddos


@app.cell
def _(asn_list, data, length, plt, timestamps_list_ddos):
    # data plot by class
    i_scale = 2.2

    plt.rcParams.update({
        'font.size': 10*i_scale,       
        'axes.labelsize': 10*i_scale,
        'xtick.labelsize': 10*i_scale,
        'ytick.labelsize': 10*i_scale,
        'legend.fontsize': 10*i_scale,
        'axes.titlesize': 12*i_scale,
    })


    interval_0 = int(length / 100)
    y_class_0 = 0

    fig_0, axes_0 = plt.subplots(len(asn_list), 1, figsize=(20, 20))

    for i_0 in range(0, len(asn_list), 1):
        x_0 = timestamps_list_ddos[:interval_0]
        ax_0 = axes_0[i_0]
        ax_0.plot(x_0, data[i_0, 10000:10000 + interval_0], label = 'data')
        ax_0.grid(True)
        #ax_0.set_xticks([])
        #ax_0.set_yticks([])
        #ax_0.xlabel('Time Index')
        ax_0.set_yticklabels([])
        ax_0.set_title(f"ASN: {asn_list[i_0]}")
    
    plt.subplots_adjust(hspace=1)
    plt.savefig("fig/class_plot.png", dpi = 300)
    plt.show()
    return


@app.cell
def _(data, length, np, plt):
    # data plot by class
    interval_1 = int(length / 100)
    y_class_1 = 0
    fig_1, axes_1 = plt.subplots(1, 1, figsize=(24, 3))
    for i_1 in range(0, 1, 1):
        x_1 = np.arange(interval_1)
        ax_1 = axes_1 if isinstance(axes_1, np.ndarray) else axes_1
        ax_1.plot(x_1, data[9, 100:100 + interval_1], label='data')
        ax_1.grid(True)
        ax_1.set_xticks([])
        ax_1.set_yticks([])

    plt.savefig("fig/single_class_plot.png", dpi = 300)
    plt.show()
    return


@app.cell
def _(asn_list, data, length, np, plt):
    # data plot
    interval_2 = int(length / 100)
    y_class_2 = 0
    fig_2, axes_2 = plt.subplots(50, 2, figsize=(24, 96))
    axes_2 = axes_2.ravel()
    for i_2, ax_2 in enumerate(axes_2):
        x_2 = np.arange(interval_2)
        for j_2 in range(0, len(asn_list), 1):
            ax_2.plot(x_2, data[j_2, interval_2 * i_2:interval_2 * (i_2 + 1)], label='data')
            ax_2.grid(True)

    plt.savefig("fig/compare_class_plot.png", dpi = 300)
    #plt.show()
    return


@app.cell
def _(asn_list, data, np, plt):
    # data plot whole
    plt.figure(figsize=(24, 6))
    x_axis_a = data.shape[1]

    asn = 6

    _x = np.arange(x_axis_a)

    plt.plot(_x, data[asn, :x_axis_a], label='AS' + str(asn_list[asn]))

    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.ylim(0.0, 1.1)
    plt.grid(True)
    plt.legend()
    plt.show()
    return


@app.cell
def _(asn_list, data, np, plt):
    # data plot whole
    plt.figure(figsize=(24, 6))
    x_axis = data.shape[1]
    _x = np.arange(x_axis)
    for _i in range(0, len(asn_list), 1):
        plt.plot(_x, data[_i, :x_axis], label='AS' + str(asn_list[_i]))
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.ylim(0.0, 1.1)
    plt.grid(True)
    plt.legend()
    plt.show()
    return


@app.cell
def _(asn_list, data, length, np):
    # Data split
    train_size = 0.5
    test_size = 0.5

    x_train = np.zeros((len(asn_list), int(length * train_size),))
    x_test = np.zeros((len(asn_list), length - int(length * train_size),))

    y_train = np.zeros((len(asn_list), int(length * train_size),))
    y_test = np.zeros((len(asn_list), length - int(length * train_size),))

    print("Train Size : ", x_train.shape, y_train.shape)
    print("Test Size : ", x_test.shape, y_test.shape) 

    x_train = data[:, :int(length * train_size)]
    x_test = data[:, int(length * train_size):]
    return x_test, x_train


@app.cell
def _(RobustScaler, asn_list, joblib, np, os, x_test, x_train):
    # data scaling
    epsilon = 1.0
    scaler_robust = RobustScaler()
    # scaler_minmax = MinMaxScaler()
    x_scaled_train = np.zeros((len(asn_list), x_train.shape[1]))
    x_scaled_test = np.zeros((len(asn_list), x_test.shape[1]))
    for _i in range(0, len(asn_list), 1):
        data_i = x_train[_i, :]
        data_i = scaler_robust.fit_transform(data_i.reshape(-1, 1))
        data_i = np.log10(data_i + epsilon)  # for train data
        x_scaled_train[_i, :] = data_i.reshape(1, -1)
        data_i = x_test[_i, :]  # data_i = np.log10(data_i + epsilon)
        data_i = scaler_robust.transform(data_i.reshape(-1, 1))
        data_i = np.log10(data_i + epsilon)
        x_scaled_test[_i, :] = data_i.reshape(1, -1)
        os.makedirs('./scaler/general/', exist_ok=True)
        joblib.dump(scaler_robust, './scaler/general/' + str(_i) + '_robust_scaler.pkl')  # for test data  # data_i = np.log10(data_i + epsilon)
    return x_scaled_test, x_scaled_train


@app.cell
def _(asn_list, np, plt, x_scaled_train):
    # scaled data plot (train)
    _interval = int(x_scaled_train.shape[1] / 100)
    _y_class = 0
    _fig, _axes = plt.subplots(50, 2, figsize=(24, 96))
    _axes = _axes.ravel()
    for _i, _ax in enumerate(_axes):
        _x = np.arange(_interval)
        for _j in range(0, len(asn_list), 1):
            _ax.plot(_x, x_scaled_train[_j, _interval * _i:_interval * (_i + 1)], label=str(_j))
            _ax.legend()
            _ax.grid(True)

    plt.savefig("fig/scale.png", dpi = 300)
    return


@app.cell
def _(asn_list, np, plt, x_scaled_test):
    # scaled data plot (test)
    _interval = int(x_scaled_test.shape[1] / 100)
    _y_class = 0
    _fig, _axes = plt.subplots(50, 2, figsize=(24, 96))
    _axes = _axes.ravel()
    for _i, _ax in enumerate(_axes):
        _x = np.arange(_interval)
        for _j in range(0, len(asn_list), 1):
            _ax.plot(_x, x_scaled_test[_j, _interval * _i:_interval * (_i + 1)], label='data')
            _ax.grid(True)
    return


@app.cell
def _(np, x_scaled_test, x_scaled_train):
    # labeling
    y_scaled_train = np.argsort(-x_scaled_train, axis = 0)
    y_scaled_test = np.argsort(-x_scaled_test, axis = 0)

    y_scaled_train_sorted = np.argsort(y_scaled_train, axis = 0)
    y_scaled_test_sorted = np.argsort(y_scaled_test, axis = 0)
    return (
        y_scaled_test,
        y_scaled_test_sorted,
        y_scaled_train,
        y_scaled_train_sorted,
    )


@app.cell
def _(x_scaled_train, y_scaled_train, y_scaled_train_sorted):
    print(x_scaled_train[:, 0])
    print(y_scaled_train[:, 0])
    print(y_scaled_train_sorted[:, 0])
    return


@app.cell
def _(np, x_scaled_test, x_scaled_train):
    np.set_printoptions(precision=2)
    print("Min element (train) : ", np.min(x_scaled_train, axis = 1))
    print("Max element (train) : ", np.max(x_scaled_train, axis = 1))
    print("Min element (test) : ", np.min(x_scaled_test, axis = 1))
    print("Max element (test) : ", np.max(x_scaled_test, axis = 1))
    return


@app.cell
def _(y_scaled_train, y_scaled_train_sorted):
    print("Label for the calss")
    print(y_scaled_train_sorted[:, :11])
    print("Label for whole")
    print(y_scaled_train[:, :11])
    print(y_scaled_train[:,1])
    return


@app.cell
def _(
    np,
    os,
    x_scaled_test,
    x_scaled_train,
    y_scaled_test,
    y_scaled_test_sorted,
    y_scaled_train,
    y_scaled_train_sorted,
):
    _dic_name = './processed_data/'
    os.makedirs(_dic_name, exist_ok=True)
    np.save(_dic_name + 'x_train.npy', x_scaled_train)
    np.save(_dic_name + 'x_test.npy', x_scaled_test)
    np.save(_dic_name + 'y_train.npy', y_scaled_train)
    np.save(_dic_name + 'y_test.npy', y_scaled_test)
    np.save(_dic_name + 'y_train_sorted.npy', y_scaled_train_sorted)
    np.save(_dic_name + 'y_test_sorted.npy', y_scaled_test_sorted)
    return


if __name__ == "__main__":
    app.run()
