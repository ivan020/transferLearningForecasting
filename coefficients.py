import math, json
import pandas as pd
from importlib import import_module
from sklearn.metrics import mean_squared_error
from fine_tuner import FineTuner as tuner
from sklearn.preprocessing import QuantileTransformer
import warnings

import os
warnings.filterwarnings("ignore")

class Parametrization:
    FEATURES_NAMES = ['lag_' + str(i + 1) for i in range(5)] + ['mean','std']
    
    def __init__(self, ticker: str, n: int = 0, batch: int = 0):
        self.ticker = ticker
        self.n = n # number of parameters
        self.batch = batch # first or second batch
        self.ml_flag = -1
        self.hyperparams = dict()
        self.scaler_X = None
        self.scaler_y = None
        
    def error_scaling(self, error_float: float) -> float:
        '''
        Scaling function:
            - will make error in range(0,1)
            - log to assure numerical stability
        '''
        return 1 - 1 / (1 + math.exp(-error_float))

    def load_data(self, dataset:str):
        '''
        Dynmaically loads the data per ticker
        '''
        return {
            'X_train':pd.read_csv(f'./data/{dataset}/{dataset}_X_train.csv', index_col='date'),
            'X_val':pd.read_csv(f'./data/{dataset}/{dataset}_X_val.csv',index_col='date'),
            'y_train':pd.read_csv(f'./data/{dataset}/{dataset}_y_train.csv',index_col='date'),
            'y_val':pd.read_csv(f'./data/{dataset}/{dataset}_y_val.csv',index_col='date')
        }

    def load_model(self, model_name: str) -> object:
        '''
        Dynamically imports a model object
        '''
        self.ml_flag = 0
        with open(f'./models_params/{model_name}.json', 'r') as jsonP:
            d = json.load(jsonP)
            estimator = getattr(import_module(d['module_name']), d['model_name'])()
            if d['is_tunable']:
                self.ml_flag = 1
                self.hyperparams = d['hyperparameters']
        return estimator

    def tune_model(self, model, X_train, y_train, X_val, y_val):
        '''
        Will return a tuned model
        '''
        best_params = tuner(self.hyperparams).fine_tune_model(model, X_train, y_train, X_val, y_val)
        
        return model.set_params(**best_params)
    
    def preprocess_data(self, X_train, X_val, y_train, y_val) -> tuple:
        '''Perform quantile transformation'''
        self.scaler_X = QuantileTransformer().fit(X_train.values)
        
        X_train_scaled = self.scaler_X.transform(X_train.values)
        X_val_scaled = self.scaler_X.transform(X_val.values)
        
        X_train = pd.DataFrame(X_train_scaled, index = X_train.index, columns = X_train.columns)
        X_val = pd.DataFrame(X_val_scaled, index = X_val.index, columns = X_val.columns)
        return X_train, X_val, y_train, y_val
        
    def get_coeff_err(self,estimator, X_train, X_val, y_train, y_val):
        '''
        Returns coefficients and the respective errors for validation and train sets
        '''
            
        X_train, X_val, y_train, y_val = self.preprocess_data(X_train, X_val, y_train, y_val)
        
        if self.ml_flag > 0:
            estimator = self.tune_model(estimator, X_train.values.tolist(),y_train.values.flatten().tolist(), X_val.values.tolist(), y_val.values.flatten().tolist())
        
        X_train = pd.concat([X_train, X_val], axis = 0)
        y_train = pd.concat([y_train, y_val], axis = 0)
        model = estimator.fit(X_train.values, y_train.values.flatten())
        
        try:
            coeff = list(map(float, model.coeff))
        except AttributeError:
            coeff = list(map(float, model.coef_))
        
        error = self.error_scaling(
                mean_squared_error(y_train.values.reshape(-1,1), model.predict(X_train.values).reshape(-1,1))
            )
        
        return coeff + [float(error)]
    
    def check_file_exists(self, file_name):
        if os.path.isfile(file_name):
            return True
        return False
    
    def __call__(self, model):
        if self.check_file_exists(f'./parametrizations/{self.ticker}_{model}.csv'):
            return pd.read_csv(f'./parametrizations/{self.ticker}_{model}.csv', index_col = 'idx')
        tickers = pd.read_csv('./data/tickers.csv')['ticker'].to_list()
        tickers = [ticker for ticker in tickers if not ticker == self.ticker]
        
        coefficients: list[list[float | str]] = [['theta_' + f for f in self.FEATURES_NAMES] + ['error_sc']] # type: ignore
        for ticker in tickers:
            data = self.load_data(ticker)
            est = self.load_model(model)
            coeff = self.get_coeff_err(est,**data)
            coefficients.append(coeff) # type: ignore
        df = pd.DataFrame(coefficients[1:], columns = coefficients[0], index = [i for i in range(len(coefficients)-1)])
        df.to_csv(f'./parametrizations/{self.ticker}_{model}.csv', index_label='idx')
        return df



