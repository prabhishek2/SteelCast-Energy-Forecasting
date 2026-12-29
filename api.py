from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from io import BytesIO

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile


app = FastAPI(title="Steel Energy Forecast API")
frontend_dir = Path(__file__).resolve().parent / "frontend"

app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/ui")
def frontend():
    return FileResponse(frontend_dir / "index.html")

# Trained model aur training ke feature names load karo
saved = joblib.load("steel_usage_model.joblib")
model = saved["model"]
features = saved["features"]


@app.get("/")
def home():
    return {"message": "Steel energy forecast API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Sirf CSV file accept karo
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="CSV file upload karo.")

    try:
        contents = await file.read()
        d = pd.read_csv(BytesIO(contents))

        required_columns = [
            "date",
            "Usage_kWh",
            "Lagging_Current_Reactive.Power_kVarh",
            "Leading_Current_Reactive_Power_kVarh",
            "CO2(tCO2)",
            "Lagging_Current_Power_Factor",
            "Leading_Current_Power_Factor",
            "NSM",
            "WeekStatus",
            "Day_of_week",
            "Load_Type",
        ]

        missing = [column for column in required_columns if column not in d.columns]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"CSV mein ye columns missing hain: {missing}",
            )

        # Category columns ko training wale numbers mein badlo
        d["WeekStatus"] = d["WeekStatus"].map({
            "Weekday": 0,
            "Weekend": 1,
        })

        d["day_of_week"] = d["Day_of_week"].map({
            "Monday": 0,
            "Tuesday": 1,
            "Wednesday": 2,
            "Thursday": 3,
            "Friday": 4,
            "Saturday": 5,
            "Sunday": 6,
        })

        d["Load_Type"] = d["Load_Type"].map({
            "Light_Load": 0,
            "Medium_Load": 1,
            "Maximum_Load": 2,
        })

        if d[["WeekStatus", "day_of_week", "Load_Type"]].isnull().any().any():
            raise HTTPException(
                status_code=400,
                detail="CSV mein category values pehchaani nahi gayi.",
            )

        # Date/time parse karke rows ko time order mein rakho
        d["date"] = pd.to_datetime(
            d["date"],
            format="%d/%m/%Y %H:%M",
            errors="coerce",
        )

        if d["date"].isnull().any():
            raise HTTPException(
                status_code=400,
                detail="Date format DD/MM/YYYY HH:MM hona chahiye.",
            )

        d = d.sort_values("date").reset_index(drop=True)

        # Training jaise hi time aur purani usage ki features banao
        d["hour"] = d["date"].dt.hour
        d["usage_15_min_ago"] = d["Usage_kWh"].shift(1)
        d["usage_30_min_ago"] = d["Usage_kWh"].shift(2)
        d["usage_45_min_ago"] = d["Usage_kWh"].shift(3)
        d["usage_1_hour_ago"] = d["Usage_kWh"].shift(4)
        d["usage_24_hours_ago"] = d["Usage_kWh"].shift(96)

        # Aakhri row mein purani readings honi chahiye
        latest = d.iloc[[-1]]

        if latest[features].isnull().any().any():
            raise HTTPException(
                status_code=400,
                detail="Prediction ke liye CSV mein kam-se-kam 24 ghante ki readings chahiye.",
            )

        # Model ko wahi columns aur wahi order do jo training mein the
        model_input = latest[features]
        prediction = float(model.predict(model_input)[0])

        latest_time = latest["date"].iloc[0]
        forecast_time = latest_time + pd.Timedelta(minutes=15)

        return {
            "forecast_time": forecast_time.strftime("%Y-%m-%d %H:%M"),
            "predicted_usage_kwh": round(prediction, 2),
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)