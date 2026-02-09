# KartikBhaba_Task2
README_KARTIKBHABA_TASK2
___________________________________________________________________________________________________________________________
* The model classifies each record into one of three categories: Light_Load, Medium_Load, Maximum_Load
+ ML pipeline structure:
Data loading - Data preprocessing - Feature engineering - Time-based train–test splitting - Model training - Model evaluation - Model comparison - Feature importance analysis - Model persistence.

| Virtual Environment Setup |
- Create virtual environment - python -m venv venv
Activate environment
* Mac/Linux - source venv/bin/activate
* Windows - venv\Scripts\activate
Install Dependencies
* pip install -r requirements.txt
Run the Program, From project root - python main.py

Dataset Description - The dataset contains a total of 35,042 records with the following key features:
| Column                               | Description                              |
|------------------------------------- |------------------------------------------|
| Date_Time                            | Timestamp of measurement                 |
| Usage_kWh                            | Energy consumption (kWh)                 |
| Lagging_Current_Reactive_Power_kVarh | Lagging reactive power                   |
| Leading_Current_Reactive_Power_kVarh | Leading reactive power                   |
| CO2                                  | Carbon emission level                    |
| Lagging_Current_Power_Factor         | Lagging power factor                     |
| Leading_Current_Power_Factor         | Leading power factor                     |
| NSM                                  | Number of seconds from midnight          |
| Load_Type                            | Target class (Light, Medium, Maximum)    |
___________________________________________________________________________________

Machine Learning Approach
* Model Used: Random Forest Classifier
Problem Type: Multiclass Classification
-> Evaluation Strategy: Time-based split
* All historical months → Training
* Most recent month → Testing

Two models are trained:
* Baseline Random Forest
* Tuned Random Forest (via RandomizedSearchCV)

Time based split - last month (91-9%)
- Training sample rows: 32064
- Testing sample rows: 2977
Peak Accuracy: 90.43 %
Best model selected with accuracy: 90.43 %

Model Performance
Typical results:
Accuracy ≈ 90%
Balanced precision, recall, and F1-score across all classes
The best-performing model is selected and saved.

-> Project Code Base Structure
assignment2_sol/
│
├── data/
│   └── load_data.csv
│
├── models/
│   └── best_model.pkl
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── splitter.py
│   ├── train.py
│   ├── evaluate.py
│   ├── feature_importance.py
│   ├── save_load.py
│   └── __init__.py
│
├── main.py
├── requirements.txt
└── README.md

- data_loader.py - Loads CSV file, cleans column names, parses datetime.
- preprocessing.py - Encodes target labels and scales numerical features.
- feature_engineering.py - Creates additional features such as: Month, Year, Total reactive power, Power factor difference
- splitter.py - Splits dataset so that last month is used as test set.
- train.py - Trains: Baseline Random Forest , Tuned Random Forest
- evaluate.py - Generates accuracy and classification report.
- feature_importance.py - Displays top important features and plots them.
- save_load.py - Saves trained model to disk.
- main.py - Controls the full pipeline.

Saved Output After execution: models/Assignment2_mod.pkl.

~ Author: Kartik Bhaba