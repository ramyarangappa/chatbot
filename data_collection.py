import pandas as pd

def load_uploaded_data(file_storage):
    df = pd.read_csv(file_storage)
    df.columns = [c.strip() for c in df.columns]
    return df
