"""
Pydantic models for the Libratio Fleet OpenEnv API.
Typed Observation, Action, and Response schemas for OpenEnv spec compliance.
"""
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

PrecisionLevel = Literal["FP32", "BF16", "FP16", "FP8", "INT8"]


class RewardPayload(BaseModel):
    score: float = Field(..., gt=0.0, lt=1.0, description="Normalized score strictly in (0, 1)")
    feedback: str = Field(..., description="Human-readable grading explanation")


class StepResponse(BaseModel):
    observation: Optional[Dict[str, Any]] = None
    reward: RewardPayload
    done: bool
    info: Dict[str, Any] = {}


class ResetRequest(BaseModel):
    task_id: str = "fleet_precision"
    scenario_id: Optional[str] = None
    session_id: Optional[str] = None


class StepRequest(BaseModel):
    action: Optional[Dict[str, Any]] = None
    session_id: Optional[str] = None


class ResetResponse(BaseModel):
    observation: Dict[str, Any]
    session_id: Optional[str] = None


class StateResponse(BaseModel):
    task_id: Optional[str] = None
    current_task: Optional[str] = None
    current_scenario_id: Optional[str] = None
    step_number: int = 0
    is_done: bool = True
    history: List[Dict[str, Any]] = []


class TaskDefinition(BaseModel):
    id: str
    task_id: str
    description: str
    difficulty: str
    max_steps: int
