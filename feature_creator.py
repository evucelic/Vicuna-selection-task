import numpy as np
import pandas as pd
import pickle

hmm_model = None
with open("hmm_model.pkl", "rb") as f:
    hmm_model = pickle.load(f)

garc_model = None
with open("garch_model.pkl", "rb") as f:
    garch_model = pickle.load(f)


# klasa koja radi isto što je rađeno u jupyter notebooku za kreiranje feature-a
class FeatureCreator:
    def __init__(
        self,
        return_lags: list = [1, 6, 12, 24],
        ma_lags: list = [12, 26],
        volume_lags: list = [6, 12, 24],
        hl_windows: list = [6, 24],
        rsi_period: int = 14,
        obv_smooth_window: int = 24
    ):
       
        self.return_lags = return_lags
        self.ma_lags = ma_lags
        self.volume_lags = volume_lags
        self.hl_windows = hl_windows
        self.rsi_period = rsi_period
        self.obv_smooth_window = obv_smooth_window
    
    def compute_features(self, data: pd.DataFrame) -> pd.DataFrame:
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not all(col in data.columns for col in required_cols):
            raise ValueError(f"Data must contain columns: {required_cols}")
        
        data = self._clean_data(data.copy())
        
        features = pd.DataFrame(index=data.index)
        
        features = self._add_return_features(features, data)
        features = self._add_price_ma_features(features, data)
        features = self._add_volume_features(features, data)
        features = self._add_technical_indicators(features, data)
        
        return features
    
    def _clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        data["Close"] = data["Close"].ffill()
        data["Open"] = data["Open"].fillna(data['Close'])
        data["High"] = data["High"].fillna(data['Close'])
        data["Low"] = data["Low"].fillna(data['Close'])
        data["Volume"] = data["Volume"].fillna(0)
        
        return data
    
    def _add_return_features(
        self, 
        features: pd.DataFrame, 
        data: pd.DataFrame
    ) -> pd.DataFrame:
        for lag in self.return_lags:
            r_t_i = np.log(data["Close"] / data["Close"].shift(lag))
            features[f"r_t_{lag}"] = r_t_i
        
        return features
    
    def _add_price_ma_features(
        self, 
        features: pd.DataFrame, 
        data: pd.DataFrame
    ) -> pd.DataFrame:
        for lag in self.ma_lags:
            features[f"sma_{lag}"] = data["Close"].rolling(window=lag).mean()
            
            features[f"ema_{lag}"] = data["Close"].ewm(span=lag).mean()
        
        if 12 in self.ma_lags and 26 in self.ma_lags:
            features["macd"] = features["ema_12"] - features["ema_26"]
        
        return features
    
    def _add_volume_features(
        self, 
        features: pd.DataFrame, 
        data: pd.DataFrame
    ) -> pd.DataFrame:
        """Add volume-based features (VMA, OBV)"""
        for lag in self.volume_lags:
            features[f"vma_{lag}"] = data["Volume"].rolling(window=lag).mean()
        
        obv = self._compute_obv(data)
        features["obv"] = pd.Series(obv).rolling(window=self.obv_smooth_window).mean()
        
        return features
    
    def _add_technical_indicators(
        self, 
        features: pd.DataFrame, 
        data: pd.DataFrame
    ) -> pd.DataFrame:
        features["rsi"] = self._compute_rsi(data["Close"], period=self.rsi_period)
        
        hl_range = data["High"] - data["Low"]
        for window in self.hl_windows:
            features[f"hl_{window}"] = hl_range.rolling(window=window).mean()
        
        return features
    
    def _compute_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        
        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _compute_obv(self, data: pd.DataFrame) -> np.ndarray:
        obv = np.zeros(len(data))
        
        for i in range(1, len(data)):
            if data["Close"].iloc[i] > data["Close"].iloc[i - 1]:
                obv[i] = obv[i - 1] + data["Volume"].iloc[i]
            elif data["Close"].iloc[i] < data["Close"].iloc[i - 1]:
                obv[i] = obv[i - 1] - data["Volume"].iloc[i]
            else:
                obv[i] = obv[i - 1]
        
        return obv
    
    def _add_hmm_state_feature(
        self,
        features: pd.DataFrame,
        hmm_model
    ) -> pd.DataFrame:
        returns = features[[f"r_t_{lag}" for lag in self.return_lags]].values
        hidden_states = hmm_model.predict(returns)
        features["hmm_state"] = hidden_states
        
        return features

    def _add_garch_state_feature(
        self,
        features: pd.DataFrame,
        garch_model
    ) -> pd.DataFrame:
        returns = features[[f"r_t_{lag}" for lag in self.return_lags]].values
        volatilities = garch_model.conditional_volatility
        features["garch_volatility"] = volatilities

        return features

    def get_feature_names(self) -> list:
        feature_names = []
        
        feature_names.extend([f"r_t_{lag}" for lag in self.return_lags])
        
        feature_names.extend([f"vma_{lag}" for lag in self.volume_lags])
        feature_names.append("obv")
        
        for lag in self.ma_lags:
            feature_names.extend([f"sma_{lag}", f"ema_{lag}"])
        
        if 12 in self.ma_lags and 26 in self.ma_lags:
            feature_names.append("macd")
        
        feature_names.append("rsi")
        feature_names.extend([f"hl_{window}" for window in self.hl_windows])
        
        return feature_names
    
