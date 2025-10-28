import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureCreator(BaseEstimator, TransformerMixin):
    
    def __init__(
        self,
        exclude_columns=None,
        lag_periods=None,
        volume_lags=None,
        ma_lags=None,
        rsi_period=14,
        hl_windows=None,
        obv_smooth_window=24
    ):
        self.exclude_columns = exclude_columns or []
        self.lag_periods = lag_periods or [1, 6, 12, 24]
        self.volume_lags = volume_lags or [6, 12, 24]
        self.ma_lags = ma_lags or [12, 26]
        self.rsi_period = rsi_period
        self.hl_windows = hl_windows or [6, 24]
        self.obv_smooth_window = obv_smooth_window
        
    def fit(self, X, y=None):
        return self
    
    def transform(self, X, y=None):
        data = X.copy()
        data = self._fill_missing_values(data)
        features = pd.DataFrame(index=data.index)
        features = self._calculate_lagged_returns(data, features)
        features = self._calculate_volume_features(data, features)
        features = self._calculate_moving_averages(data, features)
        features = self._calculate_rsi(data, features)
        features = self._calculate_hl_features(data, features)
        result = pd.concat([data, features], axis=1)
        result = self._exclude_columns(result)
        return result
    
    def compute_features(self, data):
        data = data.copy()
        data = self._fill_missing_values(data)
        features = pd.DataFrame(index=data.index)
        features = self._calculate_lagged_returns(data, features)
        features = self._calculate_volume_features(data, features)
        features = self._calculate_moving_averages(data, features)
        features = self._calculate_rsi(data, features)
        features = self._calculate_hl_features(data, features)
        result = pd.concat([data, features], axis=1)
        result = self._exclude_columns(result)
        return result
    
    def _exclude_columns(self, df):
        if self.exclude_columns:
            cols_to_drop = [col for col in self.exclude_columns if col in df.columns]
            df = df.drop(columns=cols_to_drop)
        return df
    
    def _add_garch_state_feature(self, features, garch_model):
        garch_features = features[["r_t_1"]].dropna()
        n_forecasts = len(garch_features)
        forecast = garch_model.forecast(horizon=n_forecasts, reindex=False)
        features.loc[garch_features.index, "garch_volatility"] = np.sqrt(forecast.variance.values[0, :])
        return features
    
    def _add_hmm_state_feature(self, features, hmm_model, hmm_scaler=None):
        hmm_feature_cols = ["sma_12", "rsi", "obv", "vma_6", "vma_24", "macd", "hl_6", "hl_24"]
        hmm_features = features[hmm_feature_cols].dropna()
        
        if hmm_scaler is None:
            hmm_scaler = StandardScaler()
            hmm_scaled = hmm_scaler.fit_transform(hmm_features)
        else:
            hmm_scaled = hmm_scaler.transform(hmm_features)
        
        features.loc[hmm_features.index, "hmm_state"] = hmm_model.predict(hmm_scaled)
        return features
    
    def _fill_missing_values(self, data):
        data["Close"] = data["Close"].ffill()
        data["Open"] = data["Open"].fillna(data['Close'])
        data["High"] = data["High"].fillna(data['Close'])
        data["Low"] = data["Low"].fillna(data['Close'])
        data["Trades"] = data["Trades"].fillna(0)
        data["Volume"] = data["Volume"].fillna(0)
        return data
    
    def _calculate_lagged_returns(self, data, features):
        for lag in self.lag_periods:
            r_t_i = np.log(data["Close"] / data["Close"].shift(lag))
            features[f"r_t_{lag}"] = r_t_i
        return features
    
    def _calculate_volume_features(self, data, features):
        for lag in self.volume_lags:
            vma = data["Volume"].rolling(window=lag).mean()
            features[f"vma_{lag}"] = vma
        
        obv = np.zeros(len(data))
        for i in range(1, len(data)):
            if data["Close"].iloc[i] > data["Close"].iloc[i - 1]:
                obv[i] = obv[i - 1] + data["Volume"].iloc[i]
            elif data["Close"].iloc[i] < data["Close"].iloc[i - 1]:
                obv[i] = obv[i - 1] - data["Volume"].iloc[i]
            else:
                obv[i] = obv[i - 1]
        
        obv_smooth = pd.Series(obv, index=data.index).rolling(window=self.obv_smooth_window).mean()
        features["obv"] = obv_smooth
        return features
    
    def _calculate_moving_averages(self, data, features):
        for lag in self.ma_lags:
            ma = data["Close"].rolling(window=lag).mean()
            features[f"sma_{lag}"] = ma
            ema = data["Close"].ewm(span=lag).mean()
            features[f"ema_{lag}"] = ema
        
        macd = features[f"ema_{self.ma_lags[0]}"] - features[f"ema_{self.ma_lags[1]}"]
        features["macd"] = macd
        return features
    
    def _calculate_rsi(self, data, features):
        delta = data["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(span=self.rsi_period, adjust=False).mean()
        avg_loss = loss.ewm(span=self.rsi_period, adjust=False).mean()
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        features["rsi"] = rsi
        return features
    
    def _calculate_hl_features(self, data, features):
        for window in self.hl_windows:
            features[f"hl_{window}"] = (data["High"] - data["Low"]).rolling(window=window).mean()
        return features
