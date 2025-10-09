import pytest
from pipeline import encoder_data , split_data

data = encoder_data('data-2.csv')
def test_x_y_shape():
    X,y = split_data(data)
    assert (X.shape)[0] == (y.shape)[0]