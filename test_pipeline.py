import pytest
from pipeline import encoder_data , train_test_data

data = encoder_data('data-2.csv')
def test_x_y_shape():
    X_train, X_test, y_train, y_test = train_test_data(data)
    assert (X_train.shape)[0] == (y_train.shape)[0]
    assert (X_test.shape)[0] == (y_test.shape)[0]
    