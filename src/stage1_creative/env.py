import gymnasium
from gymnasium import spaces
import numpy as np


class CreativeSelectionEnv(gymnasium.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, config: dict, seed: int = 42):
        self.n_creatives = config["n_creatives"]
        self.n_regions = config["n_regions"]
        self.n_devices = config["n_devices"]
        self.n_time_slots = config["n_time_slots"]

        self.context_dim = self.n_regions + self.n_devices + self.n_time_slots + 1
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.context_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.n_creatives)

        self._rng = np.random.default_rng(seed)
        self._ground_truth = self._init_ground_truth()
        self._current_context = np.zeros(self.context_dim, dtype=np.float32)

    def _init_ground_truth(self) -> np.ndarray:
        return self._rng.standard_normal((self.context_dim, self.n_creatives)).astype(np.float32) * 0.5

    def reset(self, seed=None, options=None):
        context = np.zeros(self.context_dim, dtype=np.float32)
        region = self._rng.integers(self.n_regions)
        device = self._rng.integers(self.n_devices)
        time_slot = self._rng.integers(self.n_time_slots)
        context[region] = 1.0
        context[self.n_regions + device] = 1.0
        context[self.n_regions + self.n_devices + time_slot] = 1.0
        context[-1] = self._rng.uniform(0, 1)
        self._current_context = context
        return context, {}

    def step(self, action: int):
        logit = self._current_context @ self._ground_truth[:, action]
        ctr = 1.0 / (1.0 + np.exp(-logit))
        reward = float(self._rng.random() < ctr)
        return self._current_context, reward, False, False, {"ctr": float(ctr)}

    def get_oracle_action(self, context: np.ndarray) -> int:
        logits = context @ self._ground_truth
        return int(np.argmax(logits))

    def get_oracle_reward(self, context: np.ndarray) -> float:
        logits = context @ self._ground_truth
        best_logit = float(np.max(logits))
        return 1.0 / (1.0 + np.exp(-best_logit))
