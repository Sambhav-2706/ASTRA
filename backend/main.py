from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.schemas import EventInput, CopilotRequest
from backend.data_store import store
from backend.intelligence import (
    predict_event,
    corridor_stress_index,
    junction_risk_ranking,
    evaluate_strategies,
    opportunity_window,
    priority_queue_limited,
    find_similar_events,
    traffic_memory,
    generate_playbook,
)
from backend.copilot import answer_copilot

app = FastAPI(
    title="ASTRA — AI Traffic Decision Intelligence",
    description="Real prototype trained on Astram event dataset",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    store.load()


@app.get("/api/health")
def health():
    store.load()
    return {
        "status": "ok",
        "dataset_events": len(store.df),
        "active_events": int((store.df["status"] == "active").sum()),
    }


@app.get("/api/stats")
def stats():
    return store.get_stats_summary()


@app.get("/api/events")
def list_events(limit: int = 100, status: str = None):
    return store.get_all_events(limit=limit, status=status)


@app.get("/api/events/active")
def active_events():
    return store.get_active_events()


@app.get("/api/events/{event_id}")
def get_event(event_id: str):
    event = store.get_event_by_id(event_id)
    if not event:
        raise HTTPException(404, "Event not found")
    prediction = predict_event(event)
    return {"event": event, "prediction": prediction}


@app.post("/api/predict")
def predict(event: EventInput):
    d = event.model_dump()
    return predict_event(d)


@app.get("/api/corridors/stress")
def corridors_stress(active_only: bool = True):
    return corridor_stress_index(active_only=active_only)


@app.get("/api/junctions/risk")
def junctions_risk(active_only: bool = True):
    return junction_risk_ranking(active_only=active_only)


@app.post("/api/strategies")
def strategies(event: EventInput):
    return evaluate_strategies(event.model_dump())


@app.post("/api/opportunity-window")
def opportunity(event: EventInput):
    return opportunity_window(event.model_dump())


@app.get("/api/priority-queue")
def queue(limit: int = 50):
    return priority_queue_limited(limit)


@app.post("/api/similar-events")
def similar(event: EventInput, k: int = 5):
    return find_similar_events(event.model_dump(), k=k)


@app.get("/api/memory/{event_id}")
def memory(event_id: str):
    result = traffic_memory(event_id)
    if "error" in result:
        raise HTTPException(404, result["error"])
    return result


@app.post("/api/playbook")
def playbook(event: EventInput):
    return generate_playbook(event.model_dump())


@app.post("/api/copilot")
def copilot(req: CopilotRequest):
    return answer_copilot(req.question, req.context_event_id)


@app.get("/api/metadata")
def metadata():
    store.load()
    return {
        "corridors": store.aggregates["corridors"],
        "event_causes": store.aggregates["event_causes"],
        "event_types": store.aggregates["event_types"],
    }
