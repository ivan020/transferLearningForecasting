from sklearn.neighbors import KernelDensity as kde
from coefficients import Parametrization as cpace
from importlib import import_module
import numpy as np
import json
import pandas as pd
from fine_tuner import FineTuner as tuner

class Transfer:
    
    def __init__(self, ticker, target, models, kde_weights = 'error_sc'):
        self.ticker = ticker
        self.target = target
        self.models = models
        self.weight_col = kde_weights
        self.estimators = []
        self.coefficients = []
        self.estimator = None
        self.is_ml = []
        self.is_tuned = [0 for _ in range(len(models))]
        self.hyperaparams = None
        self.params_space = cpace(self.ticker)
        self.kde = kde(kernel = 'gaussian',algorithm='auto')
        
    def kde_estimation(self, models):
        space = self.params_space(models)
        theta_names = [col for col in list(space.columns) if not col == self.weight_col]
        #errors are weightning factors for the density space
        thetas, weights = space[theta_names].values, space[self.weight_col].values.flatten() 
        density = self.kde.fit(thetas, sample_weight = weights)
        return density
    
    
    def load_model(self, model_name: str) -> dict[str, object]:
        '''
        Dynamically imports a model object
        '''
        with open(f'./models_params/{model_name}.json', 'r') as jsonP:
            d = json.load(jsonP)
            if not d['is_parametric']:
                raise ValueError(f'{model_name} is non-parametric model, please choose other model')
        d['estimator'] = getattr(import_module(d['module_name']), d['model_name'])()
        return d
            
    def fit(self, X_train, y_train, X_val = None, y_val = None):
        '''
        Uploads and tunes models
        '''
        for i, model in enumerate(self.models):
            model_dict: dict[str, object] = self.load_model(model)
            if not model_dict['is_parametric']:
                raise ValueError('Model {} is not parametric, please use parametric models'.format(model_dict['model_name']))
            if model_dict['is_tunable'] and not self.is_tuned[i]:
                print("FINE TUNING BEGINS")
                best_params = tuner(model_dict['hyperparameters']).fine_tune_model(model_dict['estimator'], X_train, y_train, X_val, y_val)
                model_dict['estimator'] = model_dict['estimator'].set_params(**best_params)
            self.is_tuned.append(1)
            #get coefficients of the model
            if X_val or y_val:
                X_train = pd.concat([X_train, X_val], axis = 0)
                y_train = pd.concat([y_train, y_val], axis = 0)
            estimator = model_dict['estimator'].fit(X_train, y_train)
            self.estimators.append(estimator)
            try:
                self.coefficients.append(list(map(float, estimator.coef_)))
            except AttributeError:
                self.coefficients.append(list(map(float, estimator.coeff)))
        self.is_fit = 1
        assert len(self.coefficients) == len(self.models)
        return self
    
    def predict(self, X_test):
        assert self.is_fit
        if isinstance(X_test, pd.DataFrame):
            X_test = X_test.values.tolist()
        elif isinstance(X_test, np.ndarray):
            X_test = X_test.to_list()
        y_hat = []
        density_space = self.kde_estimation(['OLS','RLM','LASSO', 'HR','ARD','BR', 'WLS'])
        for i in range(len(X_test)):
            denominator = 0
            numerator = 0
            for params in self.coefficients:
                p_k = 0
                for j in range(len(X_test[i])):
                    p_k += params[j] * X_test[i][j]
                D_k = density_space.score([params])
                numerator += D_k * p_k
                denominator += D_k
            y_hat.append(numerator / denominator)
        return y_hat
    

