import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split , cross_val_score
from sklearn.preprocessing import StandardScaler , LabelEncoder , MinMaxScaler
from sklearn.metrics import accuracy_score ,  precision_score, recall_score, f1_score ,roc_curve ,precision_recall_curve ,confusion_matrix, classification_report , roc_auc_score

# select needed columns


# clean data
def clean_data():
    data = pd.read_csv('data-2.csv')
    data = data.drop(columns=['customerID','gender','Partner'])
    data['TotalCharges'] = pd.to_numeric(data['TotalCharges'],errors='coerce')
    data = data.fillna(data['TotalCharges'].mean())
    # duplicates = data[data.duplicated(keep=False)] 
    # print(duplicates)
    # data = data.drop_duplicates()
    return data
    


# print(data.shape)
# print(data.duplicated().sum())
# print(data.isna().sum())


# data encoder
def encoder_data():
    data = clean_data()
    encoder = LabelEncoder()
    for column in data.columns:
        if data[column].dtype == 'object':
            data[column] = encoder.fit_transform(data[column])
    return data



# split/train


def train_test_data(data):
    X = data.drop(columns='Churn')
    y = data['Churn']
    X_train , X_test , y_train , y_test = train_test_split(X , y , test_size=0.2 , random_state=42)
    return  X_train , X_test , y_train , y_test


def scale_data(data):
    X_train , X_test , y_train , y_test = train_test_data(data)
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train , X_test , y_train , y_test


def train_test_model(data):
    X_train , X_test , y_train , y_test = scale_data(data)
    model = LogisticRegression(class_weight='balanced',random_state=42, max_iter=1000)
    # model = SVC(class_weight='balanced',random_state=42)
    model.fit(X_train , y_train)
    predict_y = model.predict(X_test)
    return  predict_y


# data= encoder_data()

def compar_metrics_score(data):
    X_train , X_test , y_train , y_test = train_test_data(data)
    predict_y = train_test_model(data)
    scores = {
        'accuracy':[accuracy_score(y_test , predict_y)],
        'precision_score' : [precision_score(y_test , predict_y)],
        'recall_score':[recall_score(y_test , predict_y)],
        'f1_score':[f1_score(y_test , predict_y)],
        'roc_auc_score':[roc_auc_score(y_test, predict_y)]
    }
    df_scores = pd.DataFrame(scores)
    return df_scores
    
 


# compar_metrics_score(data)

# model = SVC(random_state = 42)
# model = RandomForestClassifier(class_weight='balanced')

