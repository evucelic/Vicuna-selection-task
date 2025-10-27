from fastapi import FastAPI
from fastapi import UploadFile, File, HTTPException
from btc_predictor import BTCPredictor
from feature_creator import FeatureCreator
import pandas as pd
import uvicorn

app = FastAPI()
predictor = BTCPredictor(model_path="xgb_btc_model.json")
feature_creator = FeatureCreator()


@app.post("/predict")
def predict_btc(file: UploadFile = File(...)):
    try:
        df = pd.read_parquet(file.file)
        features = feature_creator.compute_features(df)
        prediction = predictor.predict(features)
        return {"prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

