import pickle
import pandas as pd
import numpy as np

df = np.load("./data/PEMS04/PEMS04.npz")["data"][..., 0]
data_len = len(df)
train_data = df[:int(data_len*0.7)]
mean = np.mean(train_data, 0)
std = np.std(train_data, 0)
with open('./data/PEMS04/pems04_meanstd.pk', 'wb') as f:
    pickle.dump((mean, std), f)