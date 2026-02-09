#KartikBhaba_Task2
def add_time_features(df):
    df["Month"] = df["Date_Time"].dt.month
    df["Year"] = df["Date_Time"].dt.year
    df.drop(columns=["Date_Time"], inplace=True)
    return df
