"""Load and serve real event data from the Astram dataset."""
import json
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


class DataStore:
    def __init__(self):
        self.df: pd.DataFrame = None
        self.encoders = None
        self.priority_model = None
        self.severity_model = None
        self.duration_model = None
        self.similarity_index = None
        self.feature_matrix = None
        self.event_records = None
        self.aggregates = None
        self._loaded = False

    def load(self):
        if self._loaded:
            return
        parquet_path = MODELS_DIR / "events_processed.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(
                "Processed data not found. Run: python scripts/train_models.py"
            )
        self.df = pd.read_parquet(parquet_path)
        self.encoders = joblib.load(MODELS_DIR / "encoders.pkl")
        self.priority_model = joblib.load(MODELS_DIR / "priority_model.pkl")
        self.severity_model = joblib.load(MODELS_DIR / "severity_model.pkl")
        self.duration_model = joblib.load(MODELS_DIR / "duration_model.pkl")
        self.similarity_index = joblib.load(MODELS_DIR / "similarity_index.pkl")
        self.feature_matrix = joblib.load(MODELS_DIR / "feature_matrix.pkl")
        self.event_records = joblib.load(MODELS_DIR / "event_records.pkl")
        with open(MODELS_DIR / "aggregates.json") as f:
            self.aggregates = json.load(f)
        self._loaded = True

    def get_active_events(self) -> list:
        active = self.df[self.df["status"] == "active"].copy()
        active = active.sort_values("severity_score", ascending=False)
        return self._serialize_events(active)

    def get_all_events(self, limit: int = 200, status: str = None) -> list:
        df = self.df.copy()
        if status:
            df = df[df["status"] == status]
        df = df.sort_values("start_datetime", ascending=False).head(limit)
        return self._serialize_events(df)

    def get_event_by_id(self, event_id: str) -> dict | None:
        row = self.df[self.df["id"] == event_id]
        if row.empty:
            return None
        return self._serialize_events(row)[0]

    def _serialize_events(self, df: pd.DataFrame) -> list:
        records = []
        for _, row in df.iterrows():
            records.append({
                "id": row["id"],
                "event_type": row["event_type"],
                "event_cause": row["event_cause"],
                "corridor": row["corridor"],
                "zone": row["zone"],
                "junction": row["junction"] if row["junction"] != "unknown" else None,
                "priority": row["priority"],
                "status": row["status"],
                "requires_road_closure": bool(row["road_closure"]),
                "address": row["address"] if pd.notna(row.get("address")) else None,
                "description": row["description"] if pd.notna(row.get("description")) else None,
                "latitude": float(row["latitude"]) if pd.notna(row.get("latitude")) else None,
                "longitude": float(row["longitude"]) if pd.notna(row.get("longitude")) else None,
                "start_datetime": str(row["start_datetime"]),
                "severity_score": round(float(row["severity_score"]), 1),
                "resolution_minutes": round(float(row["resolution_minutes"]), 1) if pd.notna(row.get("resolution_minutes")) else None,
                "hour": int(row["hour"]),
            })
        return records

    def encode_features(self, event: dict) -> list:
        encoders = self.encoders
        feature_names = ["event_type", "event_cause", "corridor", "zone", "junction"]
        encoded = []
        for col in feature_names:
            le = encoders[col]
            val = str(event.get(col, "unknown"))
            if val not in le.classes_:
                val = le.classes_[0]
            encoded.append(le.transform([val])[0])

        hour = event.get("hour")
        if hour is None:
            hour = datetime.now(timezone.utc).hour
        day_of_week = datetime.now(timezone.utc).weekday()
        is_planned = 1 if event.get("event_type") == "planned" else 0
        road_closure = 1 if event.get("requires_road_closure") or event.get("road_closure") else 0

        encoded.extend([int(hour), day_of_week, is_planned, road_closure])
        return encoded

    def get_stats_summary(self) -> dict:
        return {
            "total_events": len(self.df),
            "active_events": int((self.df["status"] == "active").sum()),
            "resolved_events": int((self.df["status"].isin(["resolved", "closed"])).sum()),
            "high_priority_pct": round((self.df["priority"] == "High").mean() * 100, 1),
            "avg_resolution_min": round(self.df["resolution_minutes"].mean(), 1),
            "top_corridors": self.df["corridor"].value_counts().head(5).to_dict(),
            "top_causes": self.df["event_cause"].value_counts().head(5).to_dict(),
        }


store = DataStore()
