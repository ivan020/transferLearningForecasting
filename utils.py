import math
from sklearn.metrics import mean_squared_error

def rmse(predictions, targets) -> float:
    return math.sqrt(mean_squared_error(targets, predictions))

