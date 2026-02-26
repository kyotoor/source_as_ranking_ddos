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
    from datetime import datetime
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.seasonal import STL

    return STL, datetime, np, pd, pickle, plt, seasonal_decompose


@app.cell
def _(np, pickle):
    with open('cloudflare_data/2516/values_list_layer7_ddos.pkl', 'rb') as _file:
        sample = pickle.load(_file)

    length = len(sample)
    print('The size of timeseries data :', length)

    asn_list = ["2516", "17676", "9318", "3786", "4788", "4800", "55836", "55410", "45820", "18403"]

    data = np.zeros((len(asn_list), length))

    for i in range(0, len(asn_list), 1):
        dic_name = 'cloudflare_data/' + str(asn_list[i]) + '/'
        with open(dic_name + '/values_list_layer7_ddos.pkl', 'rb') as file:
            values_list_ddos = pickle.load(file)
        data[i, :] = values_list_ddos

    with open(dic_name + '/timestamps_list_layer7_ddos.pkl', 'rb') as file:
        timestamps_list = pickle.load(file)   
    return asn_list, data, timestamps_list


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
def _(datetime):
    def normalize_datetime_list(timestamps_list):
        normalize_list = []
        for i in range(0, len(timestamps_list), 1):
            date_str = str(timestamps_list[i])# + "+00:00"
            date_time = datetime.fromisoformat(date_str)
            normalize_list.append(date_time)
        return normalize_list

    return


@app.cell
def _(STL, data, pd, seasonal_decompose):
    ratio = 100
    class_num = 3

    df = pd.DataFrame(data[class_num, 4*24*7:4*24*ratio])
    #df = pd.DataFrame(values_list[4*24*7*o:4*24*7*(10+o)])
    #df = pd.DataFrame(values_list[:4*24*7*2])
    decomposition = seasonal_decompose(df, model='additive', period= 4*24)
    decomposition = STL(df, period=4*24*1).fit()
    return decomposition, df, ratio


@app.cell
def _(decomposition, df, plt, ratio, timestamps_list):
    i_scale = 2

    plt.rcParams.update({
        'font.size': 10*i_scale,       
        'axes.labelsize': 10*i_scale,
        'xtick.labelsize': 10*i_scale,
        'ytick.labelsize': 10*i_scale,
        'legend.fontsize': 10*i_scale,
        'axes.titlesize': 12*i_scale,
    })

    x_start = 4*24*7
    x_end = 4*24*ratio
    x = timestamps_list[x_start:x_end]

    plt.figure(figsize=(12, 12))

    plt.subplot(411)
    plt.plot(x, df, label='Original')
    plt.legend(loc='best')
    #plt.set_xticklabels([])
    plt.xticks(ticks=plt.xticks()[0], labels=[])

    plt.subplot(412)
    plt.plot(x, decomposition.trend, label='Trend')
    plt.legend(loc='best')
    plt.xticks(ticks=plt.xticks()[0], labels=[])


    plt.subplot(413)
    plt.plot(x, decomposition.seasonal, label='Seasonality')
    plt.legend(loc='upper left')
    plt.xticks(ticks=plt.xticks()[0], labels=[])

    plt.subplot(414)
    plt.plot(x, decomposition.resid, label='Residuals')
    plt.legend(loc='best')
    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.xlabel('Time Index')
    plt.savefig("fig/stl.png", dpi = 300)
    plt.show()
    return


@app.cell
def _():
    # data plot whole
    # plt.figure(figsize=(24, 6))
    # x_axis = 100
    # _x = np.arange(x_axis)
    # for _i in range(0, len(asn_list), 1):
    #     plt.plot(_x, x_train[_i, :x_axis], label='AS' + str(asn_list[_i]))
    # plt.xlabel('Time')
    # plt.ylabel('Value')
    # plt.ylim(-0.5, 1.0)
    # plt.grid(True)
    # plt.legend()

    # plt.savefig("fig/compare_.png", dpi = 300)
    # plt.show()
    return


@app.cell
def _(asn_list, plt, timestamps_list, x_train):
    plt.figure(figsize=(6, 4.5))

    x_start_plot = 1200 + 7000
    x_end_plot = 1300 + 7000

    i_scale_1 = 1
    plt.rcParams.update({
        'font.size': 10*i_scale_1,
        'axes.labelsize': 10*i_scale_1,
        'xtick.labelsize': 10*i_scale_1,
        'ytick.labelsize': 10*i_scale_1,
        'legend.fontsize': 10*i_scale_1,
        'axes.titlesize': 12*i_scale_1,
    })

    x_plot = timestamps_list[x_start_plot:x_end_plot]

    for j in range(0, len(asn_list), 1):
        plt.plot(x_plot, x_train[j, x_start_plot:x_end_plot], label="AS" + str(asn_list[j]))

    plt.xlabel('Time Index')
    plt.ylabel('Amount of DDoS Attack Traffic \n After Preprocess')
    plt.ylim(-0.5, 0.8) 
    #plt.legend(bbox_to_anchor=(1.05, 0.5), loc='center left', borderaxespad=0.)
    plt.legend(
        ncol=5,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.45)
    )
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("fig/compare.png", dpi = 300)
    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
