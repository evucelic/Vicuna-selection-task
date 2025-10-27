from fastapi import FastAPI
from fastapi import UploadFile, File, HTTPException
from btc_predictor import BTCPredictor
from feature_creator import FeatureCreator
import pandas as pd
import uvicorn
import pickle

app = FastAPI()
predictor = BTCPredictor(model_path="xgb_btc_model.json")
feature_creator = FeatureCreator()

hmm_model = None
with open("hmm_model.pkl", "rb") as f:
    hmm_model = pickle.load(f)

garch_model = None
with open("garch_model.pkl", "rb") as f:
    garch_model = pickle.load(f)


@app.post("/predict")
def predict_btc(file: UploadFile = File(...)):
    try:
        df = pd.read_parquet(file.file)
        features = feature_creator.compute_features(df)
        features = feature_creator._add_hmm_state_feature(features, hmm_model)
        features = feature_creator._add_garch_state_feature(features, garch_model)
        prediction = predictor.predict(features)
        return {"prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

