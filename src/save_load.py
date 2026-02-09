#KartikBhaba_Task2
import joblib
import os
#save
def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
#load
def load_model(path):
    return joblib.load(path)
