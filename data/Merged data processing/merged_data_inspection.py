import pandas as pd

data_frame = pd.read_csv("../data/merged/philosophical_corpus.csv")
print(data_frame.head())
print("Columns : " ,data_frame.columns)
print("Infos : ", data_frame.info())
print(data_frame.describe())
print(data_frame.isnull())
print(data_frame.isnull().sum())