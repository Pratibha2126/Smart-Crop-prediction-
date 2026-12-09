import os, sqlite3
from pathlib import Path
from datetime import datetime, timezone
from werkzeug.security import generate_password_hash, check_password_hash

class Database:
    def __init__(self):
        self.mongo = None
        uri = os.getenv("MONGO_URI", "").strip()
        if uri:
            from pymongo import MongoClient
            client = MongoClient(uri, serverSelectionTimeoutMS=4000)
            client.admin.command("ping")
            self.mongo = client[os.getenv("MONGO_DATABASE", "smart_crop_prediction")]
        else:
            db_path = Path(os.getenv("SQLITE_PATH", "backend/smart_crop.db"))
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self.path = str(db_path)
            self._init_sqlite()

    def _connect(self):
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def _init_sqlite(self):
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL)""")
            con.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
                crop TEXT NOT NULL, inputs TEXT NOT NULL, confidence REAL,
                created_at TEXT NOT NULL)""")

    def create_user(self, name, email, password):
        password_hash = generate_password_hash(password)
        if self.mongo is not None:
            if self.mongo.users.find_one({"email": email}):
                return None
            result = self.mongo.users.insert_one({"name": name, "email": email, "password_hash": password_hash})
            return str(result.inserted_id)
        try:
            with self._connect() as con:
                cur = con.execute("INSERT INTO users(name,email,password_hash) VALUES(?,?,?)",
                                  (name, email, password_hash))
                return str(cur.lastrowid)
        except sqlite3.IntegrityError:
            return None

    def verify_user(self, email, password):
        if self.mongo is not None:
            user = self.mongo.users.find_one({"email": email})
            if user and check_password_hash(user["password_hash"], password):
                return str(user["_id"]), user["name"]
            return None
        with self._connect() as con:
            user = con.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            return str(user["id"]), user["name"]
        return None

    def save_prediction(self, user_id, crop, inputs, confidence):
        record = {"user_id": str(user_id), "crop": crop, "inputs": inputs,
                  "confidence": float(confidence), "created_at": datetime.now(timezone.utc).isoformat()}
        if self.mongo is not None:
            self.mongo.predictions.insert_one(record)
            return
        import json
        with self._connect() as con:
            con.execute("INSERT INTO predictions(user_id,crop,inputs,confidence,created_at) VALUES(?,?,?,?,?)",
                        (str(user_id), crop, json.dumps(inputs), float(confidence), record["created_at"]))

    def get_history(self, user_id):
        if self.mongo is not None:
            docs = list(self.mongo.predictions.find({"user_id": str(user_id)}).sort("_id", -1).limit(100))
            for d in docs:
                d["id"] = str(d.pop("_id"))
            return docs
        import json
        with self._connect() as con:
            rows = con.execute("SELECT * FROM predictions WHERE user_id=? ORDER BY id DESC LIMIT 100",
                               (str(user_id),)).fetchall()
        return [{"id": r["id"], "crop": r["crop"], "inputs": json.loads(r["inputs"]),
                 "confidence": r["confidence"], "created_at": r["created_at"]} for r in rows]
