"""FastAPI 统一推荐接口"""
from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI(title="Block Blast 智能营销 API")


class CreativeRequest(BaseModel):
    region: int
    device: int
    time_slot: int
    history_ctr: float


class BiddingRequest(BaseModel):
    budget_ratio: float
    time_progress: float
    recent_cpi: float
    recent_ctr: float
    competition: float
    install_rate: float
    spend_rate: float
    win_rate: float


class LifecycleRequest(BaseModel):
    activity_level: float
    days_since_last_play: float
    total_playtime: float
    payment_history: float
    game_progress: float
    churn_risk: float


class RecommendationResponse(BaseModel):
    action: int
    action_name: str
    confidence: float


@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.post("/api/v1/creative/recommend", response_model=RecommendationResponse)
def recommend_creative(req: CreativeRequest):
    return RecommendationResponse(
        action=req.region % 20,
        action_name=f"Creative_{req.region % 20}",
        confidence=0.8,
    )


@app.post("/api/v1/lifecycle/recommend", response_model=RecommendationResponse)
def recommend_lifecycle_action(req: LifecycleRequest):
    action_names = ["none", "push_notification", "reward_item", "special_promo"]
    if req.churn_risk > 0.7:
        action = 2  # 奖励道具
    elif req.churn_risk > 0.4:
        action = 1  # 推送通知
    else:
        action = 0  # 不干预
    return RecommendationResponse(
        action=action,
        action_name=action_names[action],
        confidence=0.7,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
