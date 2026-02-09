#KartikBhaba_Task2
from sklearn.preprocessing import LabelEncoder, StandardScaler

def encode_target(df):
    encoder = LabelEncoder()
    df["Load_Type"] = encoder.fit_transform(df["Load_Type"])
    class_names = list(encoder.classes_)
    return df, encoder, class_names

def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, scaler
