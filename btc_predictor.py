import xgboost as xgb
import numpy as np
import pandas as pd
from typing import Union

# klasa koja učitava spremljeni model iz notebooka i pravi predikcije

class BTCPredictor:
    def __init__(self, model_path: str):
        self.model = xgb.XGBRegressor()
        self.model.load_model(model_path)
        
        self.expected_features = [
            'r_t_1', 'r_t_6', 'r_t_12', 'r_t_24',
            'vma_6', 'vma_12', 'vma_24', 'obv',
            'sma_12', 'ema_12', 'sma_26', 'ema_26',
            'macd', 'rsi', 'hl_6', 'hl_24',
            'garch_volatility', 'hmm_state'
        ]
    
    def predict(self, features: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if isinstance(features, pd.DataFrame):
            if list(features.columns) != self.expected_features:
                raise ValueError(
                    f"Feature columns mismatch. Expected: {self.expected_features}"
                )
            X = features.values
        else:
            X = features
        
        if X.shape[1] != len(self.expected_features):
            raise ValueError(
                f"Expected {len(self.expected_features)} features, got {X.shape[1]}"
            )
        
        return self.model.predict(X)
    
    def get_feature_importance(self) -> pd.Series:
        importance = self.model.get_booster().get_score(importance_type='weight')
        importance_series = pd.Series(importance).reindex(self.expected_features, fill_value=0)
        return importance_series.sort_values(ascending=False)