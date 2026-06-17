from pydantic import BaseModel
from typing import Optional, List, Any


class EventInput(BaseModel):
    event_type: str
    event_cause: str
    corridor: str
    zone: str = "unknown"
    junction: str = "unknown"
    requires_road_closure: bool = False
    hour: Optional[int] = None
    description: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None


class StrategyOption(BaseModel):
    name: str
    officers: int
    barricades: int
    diversion: bool
    expected_risk_pct: float
    expected_duration_min: float


class EventPrediction(BaseModel):
    severity_score: float
    congestion_risk_score: float
    impact_category: str
    predicted_priority: str
    predicted_duration_min: float
    reasoning: dict


class CopilotRequest(BaseModel):
    question: str
    context_event_id: Optional[str] = None


class CopilotResponse(BaseModel):
    answer: str
    data_sources: List[str]
