#KartikBhaba_Task2
import pandas as pd

DATA_PATH = "data/load_data.csv"
MODEL_PATH = "models/Assignment2_Mod.pkl"
RANDOM_STATE = 42

def load_dataset():
    df = pd.read_csv(DATA_PATH)
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_")
        .str.replace(".", "_")
        .str.replace("(", "")
        .str.replace(")", "")
    )

    df["Date_Time"] = pd.to_datetime(df["Date_Time"], dayfirst=True)
    return df
