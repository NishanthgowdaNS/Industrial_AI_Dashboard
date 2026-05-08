from flask import Flask, render_template, jsonify
from flask_socketio import SocketIO
from pymongo import MongoClient
import pandas as pd
import threading, time, random
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import resample

# Flask + SocketIO setup
app = Flask(__name__)
app.config["SECRET_KEY"] = "secret!"
socketio = SocketIO(app, cors_allowed_origins="*")

# MongoDB setup
client = MongoClient("mongodb://localhost:27017/")
db = client["industrial_twin_db"]
collection = db["predicted_readings"]

# Train AI model
print("📘 Loading dataset and training AI model...")
df = pd.read_csv("ai4i2020.csv")

df_majority = df[df["Machine failure"] == 0]
df_minority = df[df["Machine failure"] == 1]
df_balanced = pd.concat([
    df_majority,
    resample(df_minority, replace=True, n_samples=len(df_majority), random_state=42)
])

X = df_balanced[[
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]]
y = df_balanced["Machine failure"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)
print("✅ Model trained successfully!")

@app.route("/")
def index():
    sample_rows = df.head(10).to_dict(orient="records")
    return render_template("index.html", dataset_sample=sample_rows)

@app.route("/readings")
def readings():
    data = list(collection.find({}, {"_id": 0}).sort("_id", -1).limit(30))
    return render_template("readings.html", data=data)

@app.route("/dataset")
def dataset():
    sample = df.head(20).to_dict(orient="records")
    columns = list(df.columns)
    return render_template("dataset.html", columns=columns, rows=sample)

@app.route("/api/readings")
def api_readings():
    data = list(collection.find({}, {"_id": 0}).sort("_id", -1).limit(30))
    return jsonify(data)

# Simulate data
def simulate_data():
    while True:
        sample = df_balanced.sample(1).copy()
        sample_df = sample[[
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]]
        sample_df.loc[:, "Air temperature [K]"] += random.uniform(-5, 5)
        sample_df.loc[:, "Process temperature [K]"] += random.uniform(-5, 5)
        sample_df.loc[:, "Torque [Nm]"] += random.uniform(-10, 10)

        scaled_sample = scaler.transform(sample_df)
        proba = model.predict_proba(scaled_sample)[0][1]

        rnd = random.random()
        if rnd < 0.33:
            proba = random.uniform(0.0, 0.3)
        elif rnd < 0.66:
            proba = random.uniform(0.3, 0.6)
        else:
            proba = random.uniform(0.6, 1.0)

        if proba < 0.3:
            hazard = "NORMAL"
        elif proba < 0.6:
            hazard = "MEDIUM"
        else:
            hazard = "CRITICAL"

        reading = {
            "temp": round(float(sample_df["Air temperature [K]"].iloc[0]), 2),
            "pressure": round(float(sample_df["Process temperature [K]"].iloc[0]), 2),
            "vibration": round(float(sample_df["Torque [Nm]"].iloc[0]), 2),
        }

        socketio.emit("sensor_reading", {"reading": reading, "hazard_level": hazard})
        collection.insert_one({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "temperature_K": reading["temp"],
            "pressure_bar": reading["pressure"],
            "vibration_mms": reading["vibration"],
            "hazard_level": hazard
        })
        time.sleep(2)

@socketio.on("connect")
def on_connect():
    print("🌐 Client connected — starting simulation...")
    threading.Thread(target=simulate_data, daemon=True).start()

if __name__ == "__main__":
    print("🚀 Running at http://localhost:5000")
    socketio.run(app, host="0.0.0.0", port=5000)
