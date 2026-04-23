
import numpy as np
from sklearn.metrics import r2_score


def calculate_rmse(true_values, predicted_values):
    errors = predicted_values - true_values
    mse = np.mean(errors ** 2)
    return float(np.sqrt(mse))


def calculate_r2(true_values, predicted_values):
    return float(r2_score(true_values, predicted_values))
