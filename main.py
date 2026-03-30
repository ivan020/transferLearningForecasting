from forecastingAlgorithm import Transfer
from sklearn.preprocessing import QuantileTransformer
import numpy as np
import pandas as pd
import sys

def forecast(TICKER):
    X_train = pd.read_csv(f'./data/eps/{TICKER}/{TICKER}_X_train.csv', index_col='date')
    X_val = pd.read_csv(f'./data/eps/{TICKER}/{TICKER}_X_val.csv', index_col='date')
    X_test = pd.read_csv(f'./data/eps/{TICKER}/{TICKER}_X_test.csv', index_col='date')
    y_train = pd.read_csv(f'./data/eps/{TICKER}/{TICKER}_y_train.csv', index_col='date')
    y_val = pd.read_csv(f'./data/eps/{TICKER}/{TICKER}_y_val.csv', index_col='date')
    y_test = pd.read_csv(f'./data/eps/{TICKER}/{TICKER}_y_test.csv', index_col='date')
    
    f = Transfer(TICKER, 'eps',['OLS','RLM',])
    
    X_train_scaled = pd.DataFrame(QuantileTransformer().fit_transform(X_train), columns = X_train.columns, index = X_train.index)
    y_train_scaled = pd.DataFrame(QuantileTransformer().fit_transform(y_train), columns = y_train.columns, index = y_train.index)
    
    X_val_scaled = pd.DataFrame(QuantileTransformer().fit_transform(X_val), columns = X_val.columns, index = X_val.index) 
    y_val_scaled = pd.DataFrame(QuantileTransformer().fit_transform(y_val), columns = y_val.columns, index = y_val.index) 
    
    f = f.fit(X_train_scaled, y_train_scaled,  X_val_scaled, y_val_scaled)
    
    scaler_x = QuantileTransformer()
    scaler_y = QuantileTransformer()
    
    X_train = pd.concat([X_train, X_val], axis = 0).values
    y_train = pd.concat([y_train, y_val], axis = 0).values.flatten()
    
    
    train_predictions = f.predict(scaler_x.fit_transform(X_train))
    train_predictions = scaler_y.fit(y_train.reshape(-1,1)).inverse_transform(train_predictions)
    
    X_test = X_test.values.tolist()
    y_test = y_test.values.flatten().tolist()
    predictions = []
    for i in range(len(X_test)):
        scaler_x = scaler_x.fit(X_train)
        scaler_y = scaler_y.fit(y_train.reshape(-1,1))
        X_train_sc = scaler_x.transform(X_train)
        y_train_sc = scaler_y.transform(y_train.reshape(-1,1))
        f = f.fit(X_train_sc, y_train_sc)
        observation = scaler_x.transform([X_test[i]])
        tgt = scaler_y.transform([[y_test[i]]])
        prediction = f.predict(observation.tolist())
        predictions.append(scaler_y.inverse_transform(prediction)[0])
        X_train = np.concatenate([X_train_sc, observation], axis = 0)
        X_train = scaler_x.inverse_transform(X_train)
        y_train = np.concatenate([y_train_sc, tgt], axis = 0)
        y_train = scaler_y.inverse_transform(y_train)
    
    predictions = train_predictions.tolist() + predictions
    return predictions
 
    

if __name__ == '__main__':
    forecast(sys.argv[1:])
