import marimo

__generated_with = "0.19.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import tensorflow as tf
    from tensorflow.keras import layers, models
    import pandas as pd
    import numpy as np
    return layers, models, np, tf


@app.cell
def _():
    data_path =  "backup/processed_data/"
    return


@app.cell
def _(np):
    # Data load
    x_train_raw = np.load("./processed_data/x_train.npy")
    y_train_raw = np.load("./processed_data/y_train.npy")
    y_train_sorted_raw = np.load("./processed_data/y_train_sorted.npy")

    x_test = np.load("./processed_data/x_test.npy")
    y_test = np.load("./processed_data/y_test.npy")
    y_test_sorted = np.load("./processed_data/y_test_sorted.npy")
    return (x_train_raw,)


@app.cell
def _(x_train_raw):
    print(x_train_raw.shape)
    print(x_train_raw[0])
    return


@app.cell
def _():
    # preprocessing

    return


@app.cell
def _(layers, models, tf):
    class TransformerBlock(layers.Layer):
        def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
            super().__init__()
            self.att = layers.MultiHeadAttention(num_heads=num_heads,
                                                  key_dim=embed_dim)
            self.ffn = models.Sequential([
                layers.Dense(ff_dim, activation="relu"),
                layers.Dense(embed_dim),
            ])
            self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
            self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
            self.dropout1 = layers.Dropout(rate)
            self.dropout2 = layers.Dropout(rate)

        def call(self, inputs, training):
            attn_output = self.att(inputs, inputs)
            attn_output = self.dropout1(attn_output, training=training)
            out1 = self.layernorm1(inputs + attn_output)

            ffn_output = self.ffn(out1)
            ffn_output = self.dropout2(ffn_output, training=training)
            return self.layernorm2(out1 + ffn_output)

        def build_transformer_ranker(window, num_as,
                                 embed_dim=64,
                                 num_heads=4,
                                 ff_dim=128,
                                 num_layers=2):

            inputs = layers.Input(shape=(window, num_as))  # (T, M)
    
            # ASごとに埋め込み（線形射影）
            x = layers.Dense(embed_dim)(inputs)  # (T, M, D)
    
            # 時系列方向に処理したいので転置
            x = tf.transpose(x, perm=[0, 2, 1, 3])  # (B, M, T, D)
            x = tf.reshape(x, (-1, window, embed_dim))  # (B*M, T, D)
    
            # Transformer Encoder
            for _ in range(num_layers):
                x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)
    
            # 最後の時刻だけ使う
            x = x[:, -1, :]  # (B*M, D)
    
            # ASスコア出力
            scores = layers.Dense(1)(x)  # (B*M, 1)
            scores = tf.reshape(scores, (-1, num_as))  # (B, M)
    
            model = models.Model(inputs, scores)
            return model

        def pairwise_ranking_loss(y_true, y_pred):
            """
            y_true, y_pred: (B, M)
            y_true = 実際の攻撃トラフィック量（大きいほど危険）
            """
    
            # 正解順位
            true_rank = tf.argsort(tf.argsort(-y_true, axis=1), axis=1)
            pred_rank = tf.argsort(tf.argsort(-y_pred, axis=1), axis=1)
    
            return tf.reduce_mean(tf.abs(tf.cast(true_rank - pred_rank, tf.float32)))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
