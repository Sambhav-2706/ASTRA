"""Train ASTRA ML models on the Astram event dataset only."""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "events.csv"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def load_and_clean() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df["start_datetime"] = pd.to_datetime(df["start_datetime"], utc=True, errors="coerce")
    df["end_datetime"] = pd.to_datetime(df["end_datetime"], utc=True, errors="coerce")
    df["resolved_datetime"] = pd.to_datetime(df["resolved_datetime"], utc=True, errors="coerce")
    df["closed_datetime"] = pd.to_datetime(df["closed_datetime"], utc=True, errors="coerce")

  # Resolution duration in minutes from real timestamps
    end_ts = df["resolved_datetime"].fillna(df["closed_datetime"])
    df["resolution_minutes"] = (end_ts - df["start_datetime"]).dt.total_seconds() / 60
    df["resolution_minutes"] = df["resolution_minutes"].clip(lower=5, upper=1440)

    df["hour"] = df["start_datetime"].dt.hour.fillna(12).astype(int)
    df["day_of_week"] = df["start_datetime"].dt.dayofweek.fillna(0).astype(int)
    df["is_planned"] = (df["event_type"] == "planned").astype(int)
    df["road_closure"] = df["requires_road_closure"].map(
        {True: 1, False: 0, "TRUE": 1, "FALSE": 0}
    ).fillna(0).astype(int)

    for col in ["event_type", "event_cause", "corridor", "zone", "junction", "priority", "status"]:
        df[col] = df[col].fillna("unknown").astype(str).str.strip()
        df[col] = df[col].replace({"NULL": "unknown", "nan": "unknown", "": "unknown"})

    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    # Severity score derived from real outcomes (duration + priority + closure)
    priority_w = df["priority"].map({"High": 1.0, "Low": 0.3}).fillna(0.5)
    duration_w = df["resolution_minutes"].fillna(60) / 120
    closure_w = df["road_closure"] * 0.3
    df["severity_score"] = np.clip((priority_w * 40 + duration_w * 30 + closure_w * 30), 0, 100)

    df["impact_category"] = pd.cut(
        df["severity_score"],
        bins=[0, 25, 50, 75, 100],
        labels=["Low", "Medium", "High", "Critical"],
        include_lowest=True,
    ).astype(str)

    return df


def fit_encoders(df: pd.DataFrame, cols: list[str]) -> dict:
    encoders = {}
    for col in cols:
        le = LabelEncoder()
        le.fit(df[col].astype(str))
        encoders[col] = le
    return encoders


def encode(df: pd.DataFrame, encoders: dict, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        le = encoders[col]
        vals = out[col].astype(str)
        known = set(le.classes_)
        vals = vals.where(vals.isin(known), "unknown")
        if "unknown" not in known:
            vals = vals.where(vals.isin(known), le.classes_[0])
        out[f"{col}_enc"] = le.transform(vals)
    return out


def train_priority_model(df: pd.DataFrame, encoders: dict):
    feature_cols = ["event_type_enc", "event_cause_enc", "corridor_enc", "zone_enc",
                    "junction_enc", "hour", "day_of_week", "is_planned", "road_closure"]
    cat_cols = ["event_type", "event_cause", "corridor", "zone", "junction", "priority"]
    encoded = encode(df, encoders, [c for c in cat_cols if c != "priority"])
    X = encoded[feature_cols].values
    y = encoders["priority"].transform(df["priority"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Priority model accuracy: {acc:.3f}")
    joblib.dump(model, MODELS_DIR / "priority_model.pkl")
    return model


def train_severity_model(df: pd.DataFrame, encoders: dict):
    feature_cols = ["event_type_enc", "event_cause_enc", "corridor_enc", "zone_enc",
                    "junction_enc", "hour", "day_of_week", "is_planned", "road_closure"]
    cat_cols = ["event_type", "event_cause", "corridor", "zone", "junction"]
    encoded = encode(df, encoders, cat_cols)
    X = encoded[feature_cols].values
    y = df["severity_score"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = xgb.XGBRegressor(n_estimators=200, max_depth=8, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    mae = mean_absolute_error(y_test, model.predict(X_test))
    print(f"Severity model MAE: {mae:.2f}")
    joblib.dump(model, MODELS_DIR / "severity_model.pkl")
    return model


def train_duration_model(df: pd.DataFrame, encoders: dict):
    valid = df[df["resolution_minutes"].notna()].copy()
    feature_cols = ["event_type_enc", "event_cause_enc", "corridor_enc", "zone_enc",
                    "junction_enc", "hour", "day_of_week", "is_planned", "road_closure"]
    cat_cols = ["event_type", "event_cause", "corridor", "zone", "junction"]
    encoded = encode(valid, encoders, cat_cols)
    X = encoded[feature_cols].values
    y = valid["resolution_minutes"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    mae = mean_absolute_error(y_test, model.predict(X_test))
    print(f"Duration model MAE (minutes): {mae:.1f}")
    joblib.dump(model, MODELS_DIR / "duration_model.pkl")
    return model


def train_similarity_index(df: pd.DataFrame, encoders: dict):
    cat_cols = ["event_type", "event_cause", "corridor", "zone", "junction"]
    encoded = encode(df, encoders, cat_cols)
    feature_cols = ["event_type_enc", "event_cause_enc", "corridor_enc", "zone_enc",
                    "junction_enc", "hour", "day_of_week", "is_planned", "road_closure"]
    X = encoded[feature_cols].values.astype(np.float64)
    nn = NearestNeighbors(n_neighbors=6, metric="euclidean")
    nn.fit(X)
    joblib.dump(nn, MODELS_DIR / "similarity_index.pkl")
    joblib.dump(X, MODELS_DIR / "feature_matrix.pkl")
    joblib.dump(df[["id", "event_type", "event_cause", "corridor", "zone", "junction",
                    "priority", "status", "address", "severity_score", "resolution_minutes",
                    "start_datetime", "description"]].to_dict("records"),
                MODELS_DIR / "event_records.pkl")
    return nn


def build_aggregates(df: pd.DataFrame) -> dict:
    """Historical patterns from real data for engines."""
    corridor_stats = {}
    for corridor, grp in df.groupby("corridor"):
        corridor_stats[corridor] = {
            "event_count": len(grp),
            "avg_severity": round(grp["severity_score"].mean(), 1),
            "avg_duration_min": round(grp["resolution_minutes"].mean(), 1),
            "high_priority_pct": round((grp["priority"] == "High").mean() * 100, 1),
            "closure_pct": round(grp["road_closure"].mean() * 100, 1),
        }

    junction_stats = {}
    for junction, grp in df[df["junction"] != "unknown"].groupby("junction"):
        junction_stats[junction] = {
            "event_count": len(grp),
            "avg_severity": round(grp["severity_score"].mean(), 1),
            "avg_duration_min": round(grp["resolution_minutes"].mean(), 1),
            "corridor": grp["corridor"].mode().iloc[0] if len(grp) else "unknown",
        }

    hour_risk = {}
    for corridor, grp in df.groupby("corridor"):
        by_hour = grp.groupby("hour")["severity_score"].mean().round(1).to_dict()
        hour_risk[corridor] = {int(k): float(v) for k, v in by_hour.items()}

    cause_impact = {}
    for cause, grp in df.groupby("event_cause"):
        cause_impact[cause] = {
            "avg_severity": round(grp["severity_score"].mean(), 1),
            "avg_duration_min": round(grp["resolution_minutes"].mean(), 1),
            "count": len(grp),
        }

    strategy_stats = {}
    for cause, grp in df.groupby("event_cause"):
        avg_dur = grp["resolution_minutes"].mean()
        if pd.isna(avg_dur):
            avg_dur = 60.0
        high_pct = (grp["priority"] == "High").mean()
        officers = max(2, min(15, int(3 + high_pct * 8 + avg_dur / 30)))
        barricades = max(1, min(8, int(1 + grp["road_closure"].mean() * 4 + high_pct * 3)))
        strategy_stats[cause] = {
            "recommended_officers": officers,
            "recommended_barricades": barricades,
            "avg_resolution_min": round(avg_dur, 1),
        }

    return {
        "corridor_stats": corridor_stats,
        "junction_stats": junction_stats,
        "hour_risk_by_corridor": hour_risk,
        "cause_impact": cause_impact,
        "strategy_stats": strategy_stats,
        "total_events": len(df),
        "active_events": int((df["status"] == "active").sum()),
        "corridors": sorted(df["corridor"].unique().tolist()),
        "event_causes": sorted(df["event_cause"].unique().tolist()),
        "event_types": sorted(df["event_type"].unique().tolist()),
    }


def main():
    print("Loading dataset...")
    df = load_and_clean()
    print(f"Events loaded: {len(df)}")

    cat_cols = ["event_type", "event_cause", "corridor", "zone", "junction", "priority"]
    encoders = fit_encoders(df, cat_cols)
    joblib.dump(encoders, MODELS_DIR / "encoders.pkl")

    train_priority_model(df, encoders)
    train_severity_model(df, encoders)
    train_duration_model(df, encoders)
    train_similarity_index(df, encoders)

    aggregates = build_aggregates(df)
    with open(MODELS_DIR / "aggregates.json", "w") as f:
        json.dump(aggregates, f, indent=2)

    # Save cleaned events for API
    df.to_parquet(MODELS_DIR / "events_processed.parquet", index=False)
    print("Training complete. Models saved to", MODELS_DIR)


if __name__ == "__main__":
    main()
