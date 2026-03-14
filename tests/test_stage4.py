"""Stage 4 测试：数据管线 + FastAPI 端点 + 系统集成"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.stage4_lifecycle.data_pipeline import generate_synthetic_data
from src.stage4_lifecycle.integration import print_system_overview
from src.stage4_lifecycle.server import app


# ===== 数据管线测试 =====

class TestDataPipeline:
    def test_generate_data_shape(self):
        data = generate_synthetic_data(n_users=100, n_steps=10, seed=0)
        obs = data["observations"]
        actions = data["actions"]
        rewards = data["rewards"]
        terminals = data["terminals"]

        assert obs.ndim == 2
        assert obs.shape[1] == 6
        assert actions.ndim == 1
        assert rewards.ndim == 1
        assert terminals.ndim == 1
        # 所有数组长度一致
        n = len(obs)
        assert len(actions) == n
        assert len(rewards) == n
        assert len(terminals) == n

    def test_generate_data_values(self):
        data = generate_synthetic_data(n_users=50, n_steps=10, seed=1)
        obs = data["observations"]
        actions = data["actions"]

        # 状态在 [0, 1] 范围内
        assert obs.min() >= 0.0
        assert obs.max() <= 1.0
        # 动作在 {0,1,2,3}
        assert set(np.unique(actions)).issubset({0, 1, 2, 3})

    def test_generate_data_has_terminals(self):
        data = generate_synthetic_data(n_users=100, n_steps=10, seed=2)
        # 至少有一些 terminal 状态
        assert data["terminals"].sum() > 0

    def test_generate_data_deterministic(self):
        data1 = generate_synthetic_data(n_users=50, n_steps=5, seed=42)
        data2 = generate_synthetic_data(n_users=50, n_steps=5, seed=42)
        np.testing.assert_array_equal(data1["observations"], data2["observations"])
        np.testing.assert_array_equal(data1["actions"], data2["actions"])

    def test_generate_data_rewards_range(self):
        data = generate_synthetic_data(n_users=200, n_steps=20, seed=3)
        rewards = data["rewards"]
        # 流失惩罚 = -10, 最大付费奖励 ~10
        assert rewards.min() >= -10.0
        assert rewards.max() <= 10.0


# ===== FastAPI 端点测试 =====

class TestServer:
    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_creative_recommend(self, client):
        resp = client.post("/api/v1/creative/recommend", json={
            "region": 3,
            "device": 1,
            "time_slot": 2,
            "history_ctr": 0.05,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "action" in data
        assert "action_name" in data
        assert "confidence" in data

    def test_lifecycle_recommend(self, client):
        resp = client.post("/api/v1/lifecycle/recommend", json={
            "activity_level": 0.5,
            "days_since_last_play": 0.3,
            "total_playtime": 0.4,
            "payment_history": 0.1,
            "game_progress": 0.6,
            "churn_risk": 0.2,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["action"] == 0  # 低风险 → 不干预
        assert data["action_name"] == "none"

    def test_lifecycle_high_churn_risk(self, client):
        resp = client.post("/api/v1/lifecycle/recommend", json={
            "activity_level": 0.1,
            "days_since_last_play": 0.9,
            "total_playtime": 0.2,
            "payment_history": 0.0,
            "game_progress": 0.1,
            "churn_risk": 0.8,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["action"] > 0  # 高风险 → 应该干预
        assert data["action"] == 2  # 奖励道具
        assert data["action_name"] == "reward_item"

    def test_lifecycle_medium_churn_risk(self, client):
        resp = client.post("/api/v1/lifecycle/recommend", json={
            "activity_level": 0.4,
            "days_since_last_play": 0.5,
            "total_playtime": 0.3,
            "payment_history": 0.2,
            "game_progress": 0.4,
            "churn_risk": 0.5,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["action"] == 1  # 中风险 → 推送通知
        assert data["action_name"] == "push_notification"


# ===== 集成测试 =====

class TestIntegration:
    def test_print_system_overview(self, capsys):
        print_system_overview()
        captured = capsys.readouterr()
        assert "Block Blast" in captured.out
        assert "Stage 1" in captured.out
        assert "Stage 4" in captured.out
        assert "CQL" in captured.out
