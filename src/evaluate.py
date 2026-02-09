#KartikBhaba_Task2
from sklearn.metrics import classification_report, accuracy_score
import pandas as pd

def evaluate_full(model, X_test, y_test, class_names):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report_dict = classification_report(
        y_test,
        preds,
        target_names=class_names,
        output_dict=True
    )
    
    report_df = pd.DataFrame(report_dict).transpose()
    return acc, report_df
