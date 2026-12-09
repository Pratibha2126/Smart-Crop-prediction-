import os, json
from pathlib import Path
from functools import wraps
from flask import Flask, request, jsonify, g
from flask_cors import CORS
from dotenv import load_dotenv
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
import joblib, numpy as np, requests
try:
    from .db import Database
except ImportError:
    from db import Database

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
app = Flask(__name__, static_folder=str(ROOT / "frontend" / "dist"), static_url_path="")
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "development-only-change-me")
CORS(app, resources={r"/api/*": {"origins": ["http://localhost:5173", "http://127.0.0.1:5173"]}})
serializer = URLSafeTimedSerializer(app.config["SECRET_KEY"], salt="smart-crop-auth")
db = Database()

MODEL_PATH = ROOT / "backend" / "data" / "crop_model.joblib"
METRICS_PATH = ROOT / "backend" / "data" / "model_metrics.json"
if not MODEL_PATH.exists():
    try:
        from .ml.train_model import main as train_model
    except ImportError:
        from ml.train_model import main as train_model
    train_model()
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURES = bundle["features"]

def token_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        header = request.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return jsonify({"error": "Authentication required"}), 401
        try:
            payload = serializer.loads(header[7:], max_age=60*60*24*7)
            g.user_id = payload["user_id"]
            g.user_name = payload["name"]
        except (BadSignature, SignatureExpired, KeyError):
            return jsonify({"error": "Invalid or expired session. Please log in again."}), 401
        return fn(*args, **kwargs)
    return wrapper

@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "service": "Smart Crop Prediction API",
                    "model": bundle.get("model_name"), "model_notice": bundle.get("training_data_notice")})

@app.post("/api/auth/register")
def register():
    data = request.get_json(silent=True) or {}
    name, email, password = (str(data.get(k, "")).strip() for k in ("name", "email", "password"))
    if not name or "@" not in email or len(password) < 8:
        return jsonify({"error": "Enter a name, valid email and password with at least 8 characters."}), 400
    user_id = db.create_user(name, email.lower(), password)
    if not user_id:
        return jsonify({"error": "An account with this email already exists."}), 409
    token = serializer.dumps({"user_id": user_id, "name": name})
    return jsonify({"token": token, "user": {"id": user_id, "name": name}}), 201

@app.post("/api/auth/login")
def login():
    data = request.get_json(silent=True) or {}
    result = db.verify_user(str(data.get("email", "")).strip().lower(), str(data.get("password", "")))
    if not result:
        return jsonify({"error": "Incorrect email or password."}), 401
    user_id, name = result
    token = serializer.dumps({"user_id": user_id, "name": name})
    return jsonify({"token": token, "user": {"id": user_id, "name": name}})

@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        values = {key: float(data[key]) for key in FEATURES}
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Provide numeric values for N, P, K, temperature, humidity, ph and rainfall."}), 400
    limits = {"N": (0, 140), "P": (0, 145), "K": (0, 205), "temperature": (0, 50),
              "humidity": (0, 100), "ph": (0, 14), "rainfall": (0, 500)}
    for key, (low, high) in limits.items():
        if not low <= values[key] <= high:
            return jsonify({"error": f"{key} must be between {low} and {high}."}), 400
    row = np.array([[values[k] for k in FEATURES]])
    crop = str(model.predict(row)[0])
    confidence = float(np.max(model.predict_proba(row)[0])) if hasattr(model, "predict_proba") else 0.0
    result = {"crop": crop, "confidence": round(confidence * 100, 2),
              "notice": "Illustrative demo model trained on synthetic data. Not agronomic advice.",
              "model": bundle.get("model_name")}
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        try:
            payload = serializer.loads(auth[7:], max_age=60*60*24*7)
            db.save_prediction(payload["user_id"], crop, values, confidence * 100)
            result["saved"] = True
        except Exception:
            result["saved"] = False
    return jsonify(result)

@app.get("/api/history")
@token_required
def history():
    return jsonify({"items": db.get_history(g.user_id)})

DEMO_COMMODITIES = [
    {"id": 1, "name": "Wheat"}, {"id": 2, "name": "Rice"},
    {"id": 3, "name": "Maize"}, {"id": 4, "name": "Soybean"},
    {"id": 5, "name": "Cotton"}, {"id": 6, "name": "Onion"}
]
DEMO_MARKET = [
    {"date":"2026-12-01","commodity":"Wheat","market":"Demo market","modal_price":2580,"arrival":120},
    {"date":"2026-12-02","commodity":"Wheat","market":"Demo market","modal_price":2600,"arrival":132},
    {"date":"2026-12-03","commodity":"Wheat","market":"Demo market","modal_price":2570,"arrival":118},
    {"date":"2026-12-04","commodity":"Wheat","market":"Demo market","modal_price":2640,"arrival":145},
    {"date":"2026-12-05","commodity":"Wheat","market":"Demo market","modal_price":2670,"arrival":151},
    {"date":"2026-12-06","commodity":"Wheat","market":"Demo market","modal_price":2650,"arrival":139},
    {"date":"2026-12-07","commodity":"Wheat","market":"Demo market","modal_price":2710,"arrival":160}
]

def ceda_get(path, params=None):
    base = os.getenv("CEDA_BASE_URL", "").rstrip("/")
    header_name = os.getenv("CEDA_AUTH_HEADER_NAME", "").strip()
    api_key = os.getenv("CEDA_API_KEY", "").strip()
    if not base or not path:
        raise RuntimeError("CEDA endpoint path is not configured. See README and official CEDA documentation.")
    headers = {"Accept": "application/json"}
    if api_key:
        if not header_name:
            raise RuntimeError("CEDA_AUTH_HEADER_NAME must match the official documentation.")
        prefix = os.getenv("CEDA_AUTH_PREFIX", "")
        headers[header_name] = f"{prefix} {api_key}".strip() if prefix else api_key
    response = requests.get(base + "/" + path.lstrip("/"), headers=headers,
                            params=params or {}, timeout=float(os.getenv("CEDA_TIMEOUT_SECONDS", "20")))
    response.raise_for_status()
    return response.json()

def demo_mode():
    return os.getenv("MARKET_DEMO_MODE", "true").lower() == "true"

@app.get("/api/market/commodities")
def commodities():
    if demo_mode():
        return jsonify({"source":"DEMO SAMPLE DATA — not live CEDA data", "items":DEMO_COMMODITIES})
    try:
        path = os.getenv("CEDA_COMMODITIES_PATH", "")
        if not path:
            raise RuntimeError("CEDA_COMMODITIES_PATH is not configured.")
        return jsonify({"source":"CEDA Agri-Market", "data":ceda_get(path)})
    except Exception as exc:
        return jsonify({"error":str(exc), "source":"CEDA", "items":[]}), 502

@app.get("/api/market/data")
def market_data():
    if demo_mode():
        return jsonify({"source":"DEMO SAMPLE DATA — not live CEDA data", "items":DEMO_MARKET})
    try:
        path = os.getenv("CEDA_MARKET_DATA_PATH", "")
        if not path:
            raise RuntimeError("CEDA_MARKET_DATA_PATH is not configured.")
        # Query parameters are forwarded as supplied; exact required parameters
        # must be confirmed from CEDA's official API documentation.
        params = request.args.to_dict(flat=True)
        return jsonify({"source":"CEDA Agri-Market", "data":ceda_get(path, params)})
    except Exception as exc:
        return jsonify({"error":str(exc), "source":"CEDA"}), 502

@app.get("/api/model/metrics")
def model_metrics():
    if METRICS_PATH.exists():
        return jsonify(json.loads(METRICS_PATH.read_text(encoding="utf-8")))
    return jsonify({"error":"Train model first"}), 404

@app.get("/")
def frontend_index():
    from flask import send_from_directory
    return send_from_directory(app.static_folder, "index.html")

@app.get("/<path:path>")
def frontend_routes(path):
    from flask import send_from_directory
    if path.startswith("api/"):
        return jsonify({"error": "API endpoint not found"}), 404
    target = Path(app.static_folder) / path
    if target.is_file():
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, "index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "7860")),
            debug=os.getenv("FLASK_DEBUG", "false").lower() == "true")
