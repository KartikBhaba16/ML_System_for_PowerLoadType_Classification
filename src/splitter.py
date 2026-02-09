#KartikBhaba_Task2
def time_based_split(df):
#Split_time,train 91.5%,test 8.5%_Recent month test
    last_year = df["Year"].max()
    last_month = df[df["Year"] == last_year]["Month"].max()
    test = df[
        (df["Year"] == last_year) &
        (df["Month"] == last_month)
    ]
    train = df.drop(test.index)
    return train, test
