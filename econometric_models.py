import numpy as np
import statsmodels.api as sm
from scipy.linalg import toeplitz
from abc import ABC, abstractmethod

class EconModel(ABC):
    
    @abstractmethod
    def __init__(self):
        ...
        
    @abstractmethod
    def fit(self, X_train, y_train) -> object:
        ...
        
    @abstractmethod
    def predict(self, X_test) -> list[float]:
        ...



    
class OLS(EconModel):
    
    def __init__(self):
        self.coeff: list[float] = None #type: ignore
        self.is_fit = 0
        
    def fit(self, X_train, y_train):
        model = sm.OLS(y_train, X_train).fit()
        self.coeff = list(map(float, model.params))
        self.is_fit = 1
        return self
    
    def predict(self, X_test) -> list[float]:
        assert self.is_fit
        predictions = []
        for i in range(len(X_test)):
            prediction = 0
            for j in range(len(self.coeff)):
                prediction += self.coeff[j] * X_test[i][j]
            predictions.append(prediction)
                
        return predictions
                
                
class GLS(EconModel):
    
    def __init__(self):
        self.coeff: list[float] = None # type: ignore
        self.is_fit = None
        
    def fit(self, X_train, y_train):
        ols_resid = sm.OLS(y_train, X_train).fit().resid
        res_fit = sm.OLS(ols_resid[1:], ols_resid[:-1]).fit()
        rho = res_fit.params
        order = toeplitz(np.arange(len(X_train)))
        sigma = rho ** order
        sigma[~np.isfinite(sigma)] = 1.0
        gls_model = sm.GLS(y_train, X_train, sigma = sigma)
        gls_results = gls_model.fit()
        self.coeff = list(map(float, gls_results.params))
        self.is_fit = 1
        return self
    
    def predict(self, X_test) -> list[float]:
        assert self.is_fit
        predictions = []
        for i in range(len(X_test)):
            prediction = 0
            for j in range(len(self.coeff)):
                prediction += self.coeff[j] * X_test[i][j]
            predictions.append(prediction)
        return predictions
    
class WLS(EconModel):
    
    def __init__(self):
        self.coeff:list[float] = None # type: ignore
        self.is_fit = 0
        
    def fit(self, X_train, y_train) -> object:
        wt = 1 / sm.OLS(y_train,X_train).fit().fittedvalues**2
        wt[~np.isfinite(wt)] = 0.0
        fit_wls = sm.WLS(y_train, X_train, weights = wt).fit()
        self.coeff = list(map(float, fit_wls.params))
        self.is_fit = 1
        return self
        
    def predict(self, X_test) -> list[float]:
        predictions = []
        for i in range(len(X_test)):
            prediction = 0
            for j in range(len(self.coeff)):
                prediction += self.coeff[j] * X_test[i][j]
            predictions.append(prediction)    
        return predictions
    
    
class RLM(EconModel):
    
    def __init__(self):
        self.coeff:list[float] = None #type: ignore
        self.is_fit = 0
        
    def fit(self, X_train, y_train) -> object:
        rlm_model = sm.RLM(y_train, X_train, M = sm.robust.norms.HuberT())
        rlm_result = rlm_model.fit()
        self.coeff = list(map(float, rlm_result.params))
        self.is_fit = 1
        return self
        
    def predict(self, X_test) -> list[float]:
        predictions = []
        for i in range(len(X_test)):
            prediction = 0
            for j in range(len(self.coeff)):
                prediction += self.coeff[j] * X_test[i][j]
            predictions.append(prediction)
        return predictions

