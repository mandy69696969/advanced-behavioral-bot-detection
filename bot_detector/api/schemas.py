from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class MouseEvent(BaseModel):
    t: float = Field(..., description="Timestamp in ms from session start")
    ev: str = Field(..., description="Event type: mm|md|mu|cl|sc|wh|ml|me")
    x: float = Field(default=0.0)
    y: float = Field(default=0.0)
    b: int = Field(default=0, description="Mouse buttons bitmask")
    tgt: str = Field(default="", description="Target element tagName")
    dx: float = Field(default=0.0, description="movementX")
    dy: float = Field(default=0.0, description="movementY")
    sx: Optional[float] = Field(default=None, description="scrollX (scroll events only)")
    sy: Optional[float] = Field(default=None, description="scrollY (scroll events only)")

class ScoreRequest(BaseModel):
    session_id: str
    events: List[MouseEvent]
    target_x: float = Field(default=640.0)
    target_y: float = Field(default=360.0)
    context: Optional[Dict] = Field(default=None, description="Optional page context")

class ScoreResponse(BaseModel):
    session_id: str
    score: float = Field(..., ge=0.0, le=1.0)
    stage: str
    triggered_rules: List[str]
    xgb_score: Optional[float]
    transformer_score: Optional[float]
    confidence: str
    action: str = Field(..., description="pass|flag|challenge|block")
    latency_ms: float
