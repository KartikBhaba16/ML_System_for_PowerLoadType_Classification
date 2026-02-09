# KartikBhaba_Task2
from src.data_loader import load_dataset, MODEL_PATH
from src.preprocessing import encode_target, scale_features
from src.feature_engineering import add_time_features
from src.splitter import time_based_split
from src.train import train_models
from src.evaluate import evaluate_full
from src.save_load import save_model

def print_report(title, acc, report_df):
    print(f"\n================ {title} ================\n")
    print(f"Accuracy: {round(acc*100,2)} %\n")
    print(report_df)
    print("\n===================================================\n")

def main():
    print("Task2_KartikBhaba")
    df = load_dataset()
    print("Loaded the dataset 'load_data.csv'.")
    df = add_time_features(df)
    df, encoder, class_names = encode_target(df)
    print("\nTime based split - last month (91-9%)")
    train, test = time_based_split(df)
    print("Training sample rows:", len(train))
    print("Testing sample rows:", len(test))
    #Train_Test block
    X_train = train.drop("Load_Type", axis=1)
    y_train = train["Load_Type"]
    X_test = test.drop("Load_Type", axis=1)
    y_test = test["Load_Type"]

    #print("\nScaling features.")
    X_train, X_test, scaler = scale_features(X_train, X_test)
    print("\nTraining models >>>")
    baseline_model, tuned_model = train_models(X_train, y_train)

    print("\nEvaluating Baseline Model...>")
    acc_base, report_base = evaluate_full(
        baseline_model, X_test, y_test, class_names
    )
    print("\nEvaluating Tuned Model...>")
    acc_tuned, report_tuned = evaluate_full(
        tuned_model, X_test, y_test, class_names
    )

    print_report("Baseline Random Forest", acc_base, report_base)
    print_report("Tuned Random Forest", acc_tuned, report_tuned)
    print("\nSelecting best model...")
    best_model = baseline_model if acc_base > acc_tuned else tuned_model
    best_acc = max(acc_base, acc_tuned)
    print(f"Best model selected with accuracy: {round(best_acc*100,2)} %")
    print("\nSaving model.")
    save_model(best_model, MODEL_PATH)
    print("\nPipeline completed.")

if __name__ == "__main__":
    main()
