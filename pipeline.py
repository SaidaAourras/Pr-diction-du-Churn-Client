import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


# clean data
def clean_data(file_Name):
    data = pd.read_csv(file_Name)
    data = data.drop(columns=["customerID", "gender", "Partner"])
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.fillna(data["TotalCharges"].mean())
    return data


# data encoder
def encoder_data(file_Name):
    data = clean_data(file_Name)
    encoder = LabelEncoder()
    for column in data.columns:
        if data[column].dtype == "object":
            data[column] = encoder.fit_transform(data[column])
    return data


# split/train


def split_data(data):
    X = data.drop(columns="Churn")
    y = data["Churn"]
    return X, y


def train_test_data(data):
    X, y = split_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test


def scale_data(data):
    X_train, X_test, y_train, y_test = train_test_data(data)
    scaler = MinMaxScaler()
    X_train_copy = X_train.copy()
    X_test_copy = X_test.copy()
    cols = ['tenure','MonthlyCharges', 'TotalCharges']
    
    X_train_copy[cols] = scaler.fit_transform(X_train_copy[cols])
    print(X_train_copy)
    X_test_copy[cols] = scaler.transform(X_test_copy[cols])
    
    return X_train_copy, X_test_copy, y_train, y_test


def train_test_model(data, model):
    X_train, X_test, y_train, y_test = scale_data(data)
    model.fit(X_train, y_train)
    predict_y = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return predict_y, y_proba


def plot_curve(x, y, x_label, y_label, curve_title):
    plt.plot(x, y)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(curve_title)
    plt.grid(True)
    plt.show()


def result_score(data):
    X_train, X_test, y_train, y_test = train_test_data(data)
    predict_y, y_proba = train_test_model(
        data,
        LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000),
        # SVC(class_weight="balanced", random_state=42, max_iter=10000),
        # RandomForestClassifier(class_weight="balanced", random_state=42),
    )

    scores = pd.DataFrame(
        {
            "accuracy": [accuracy_score(y_test, predict_y)],
            "precision_score": [precision_score(y_test, predict_y)],
            "recall_score": [recall_score(y_test, predict_y)],
            "f1_score": [f1_score(y_test, predict_y)],
            "roc_auc_score": [roc_auc_score(y_test, y_proba)],
        }
    )

    # ROC_CURVE
    roc_auc_score_ = roc_auc_score(y_test, y_proba)
    print(roc_auc_score_)

    fpr, tpr, a = roc_curve(y_test, y_proba)
    plot_curve(fpr, tpr, "FPR", "TPR", "Courbe ROC")

    # PR CURVE
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    plot_curve(recall, precision, "recall", "precision", "PR Courbe ")
    return scores


data = encoder_data("data-2.csv")
print(result_score(data))

# model = SVC(random_state = 42)
# model = RandomForestClassifier(class_weight='balanced')
