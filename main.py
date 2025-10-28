from fastapi import FastAPI, UploadFile, File, HTTPException
from btc_predictor import BTCPredictor
from feature_creator import FeatureCreator
import pandas as pd
import uvicorn
import pickle

app = FastAPI()
predictor = BTCPredictor(model_path="xgb_btc_model.json")
feature_creator = FeatureCreator(exclude_columns=['target', 'label', 'y'])

with open("hmm_model.pkl", "rb") as f:
    hmm_model = pickle.load(f)

with open("garch_model.pkl", "rb") as f:
    garch_model = pickle.load(f)


REQUIRED_COLUMNS = ['Open', 'High', 'Low', 'Close', 'Volume', 'Trades']

@app.post("/predict")
def predict_btc(file: UploadFile = File(...)):
    if not str(file.filename).endswith(".parquet"):
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid file format. Expected .parquet file, got {file.filename}"
        )
    try:
        df = pd.read_parquet(file.file)
        missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {missing_columns}. Required: {REQUIRED_COLUMNS}"
            )
        features = feature_creator.compute_features(df)
        features = feature_creator._add_garch_state_feature(features, garch_model)
        features = feature_creator._add_hmm_state_feature(features, hmm_model)
        prediction = predictor.predict(features)
        return {"prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    

@app.get("/")
def get_info():
    return {
        "api_name": "BTC 12-hour log return Predictor",
        "description": "Api verzija algoritma iz notebooka za predikciju 12-satnog logaritamskog prinosa BTC-a koristeći XGBoost model.",
        "endpoints": {
            "/": {
                "method": "GET",
                "description": "Api informacije"
            },
            "/predict": {
                "method": "POST",
                "description": "Upload OHLCV parquet podatke i dobi natrag predikcije modela",
                "content_type": "multipart/form-data",
                "file_parameter": "file"
            },
            "/docs": {
                "method": "GET",
                "description": "Swagger dokumentacija preko koje se može testirati API"
            }
        },
        "usage": {
            "format": "Parquet datoteka",
            "potrebne_kolone": ["Open", "High", "Low", "Close", "Volume", "Trades"],
            "frekvencija": "Satna (preporučeno)",
            "min_redova": "26+ za sve značajke"
        },
        "primjer_zahtjeva": 'curl -X POST "http://localhost:8000/predict" -F "file=@btc_data.parquet"',
        "primjer_odgovora": {
            "prediction": [0.0123, 0.0145, 0.0098]
        },
        "značajke": [
            "Povrati s lagom (1h, 6h, 24h)",
            "Volume MA, OBV, SMA/EMA, MACD, RSI",
            "GARCH volatilnost, HMM stanja"
        ]
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
