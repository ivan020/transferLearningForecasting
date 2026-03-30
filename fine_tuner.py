import sys, itertools
from utils import rmse

class FineTuner:
    def __init__(self, params):
        self.grid_params = params

    def make_grid_space(self):
        keys, values = zip(*self.grid_params.items())
        return [
            dict(zip(keys, c)) for c in 
            list(itertools.product(*values))
        ]
        
    def fine_tune_model(self,model, X_train, y_train, X_val, y_val):
        tmp_val = None
        best = None
        grid_space = self.make_grid_space()
        for idx, grid in enumerate(grid_space):
            sys.stdout.flush()
            fit = model.set_params(**grid).fit(X_train, y_train)
            val_score = rmse(y_val, fit.predict(X_val))
            if idx == 0:
                tmp_val = val_score
                best = 0
            else: 
                if val_score < tmp_val:
                    tmp_val = val_score
                    best = idx
        return grid_space[best]
