import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import os
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    return DataLoader, TensorDataset, nn, np, os, torch


@app.cell
def _():
    # magic command not supported in marimo; please file an issue to add support
    # %run param.ipynb
    return


@app.cell
def _():
    val_rate = 0.2
    window_size = 4 * 24 * 7
    prediction_window_size_lstm = 4 * 24 * 7
    batch_size_lstm = 64
    stl_window = 4 * 12
    random_seed = 42
    return batch_size_lstm, window_size


@app.cell
def _(TensorDataset, torch):
    # Check that it is possible to use GPU
    print("MPS available:", torch.backends.mps.is_available())
    print("MPS built:", torch.backends.mps.is_built())

    torch.serialization.add_safe_globals([TensorDataset])
    return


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
    folder_path = './lstm/'
    os.makedirs(folder_path, exist_ok = True)

    folder_path_data = './processed_data/simple_lstm_data/'
    os.makedirs(folder_path_data, exist_ok = True)

    folder_path_model = './models/simple_lstm_models/'
    os.makedirs(folder_path_model, exist_ok = True)
    return


@app.cell
def _(TensorDataset, batch_size_lstm, np, torch, window_size, x_test, x_train):
    # Data process
    for _i in range(0, x_train.shape[0], 1):
        batch_size = batch_size_lstm
        length_train = x_train.shape[1]
        length_test = x_test.shape[1]
        x_lstm, y_lstm = ([], [])
        test_x_lstm, test_y_lstm = ([], [])
        for j in range(0, length_train - window_size, 1):
            x_lstm.append(x_train[_i, j:j + window_size])
            y_lstm.append(x_train[_i, j + window_size])
        for j in range(0, length_test - window_size, 1):
            test_x_lstm.append(x_test[_i, j:j + window_size])
            test_y_lstm.append(x_test[_i, j + window_size])
        x_lstm = np.array(x_lstm)
        y_lstm = np.array(y_lstm)
        test_x_lstm = np.array(test_x_lstm)
        test_y_lstm = np.array(test_y_lstm)
        x_lstm = torch.tensor(x_lstm, dtype=torch.float32).unsqueeze(-1)
        y_lstm = torch.tensor(y_lstm, dtype=torch.float32).unsqueeze(-1)
        test_x_lstm = torch.tensor(test_x_lstm, dtype=torch.float32).unsqueeze(-1)
        test_y_lstm = torch.tensor(test_y_lstm, dtype=torch.float32).unsqueeze(-1)
        val_size = int(0.2 * length_train)
        train_x_lstm, val_x_lstm = (x_lstm[:-val_size], x_lstm[-val_size:])
        train_y_lstm, val_y_lstm = (y_lstm[:-val_size], y_lstm[-val_size:])
        _train_dataset = TensorDataset(train_x_lstm, train_y_lstm)
        _val_dataset = TensorDataset(val_x_lstm, val_y_lstm)
        test_dataset = TensorDataset(test_x_lstm, test_y_lstm)
        torch.save(_train_dataset, 'processed_data/simple_lstm_data/' + str(_i) + '_train_dataset.pt')
        torch.save(_val_dataset, 'processed_data/simple_lstm_data/' + str(_i) + '_val_dataset.pt')
        torch.save(test_dataset, 'processed_data/simple_lstm_data/' + str(_i) + '_test_dataset.pt')  # Validation Data
    return (batch_size,)


@app.cell
def _(DataLoader, batch_size, nn, torch, x_train):
    # Model LSTM
    torch.manual_seed(42)
    epochs = 100
    patience = 5
    length = x_train.shape[1]
    for _i in range(0, x_train.shape[0], 1):
        _train_dataset = torch.load('processed_data/simple_lstm_data/' + str(_i) + '_train_dataset.pt')
        _val_dataset = torch.load('processed_data/simple_lstm_data/' + str(_i) + '_val_dataset.pt')
        train_loader = DataLoader(_train_dataset, batch_size=batch_size, shuffle=False)
        val_loader = DataLoader(_val_dataset, batch_size=batch_size, shuffle=False)

        class LSTMModel(nn.Module):

            def __init__(self, input_size=1, hidden_size=50, output_size=1):
                super().__init__()
                self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
                self.fc = nn.Linear(hidden_size, output_size)

            def forward(self, x):
                out, _ = self.lstm(x)
                out = self.fc(out[:, -1, :])
                return out
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        model = LSTMModel().to(device)
        criterion = nn.L1Loss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
        best_val_loss = float('inf')
        counter = 0
        for epoch in range(epochs):
            model.train()
            train_loss = 0
            for xb, yb in train_loader:
                xb, yb = (xb.to(device), yb.to(device))
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * xb.size(0)
            train_loss /= len(train_loader.dataset)
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = (xb.to(device), yb.to(device))
                    pred = model(xb)
                    loss = criterion(pred, yb)
                    val_loss += loss.item() * xb.size(0)
            val_loss /= len(val_loader.dataset)
            print(f'Epoch {epoch + 1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                counter = 0
                torch.save(model.state_dict(), 'models/simple_lstm_models/' + str(_i) + '_lstm_model.pt')  #if epoch == 0: print(pred.shape, pred)
            else:
                counter += 1
                if counter >= patience:
                    print('Early stopping triggered')
                    break  # Early Stopping
    return


if __name__ == "__main__":
    app.run()
