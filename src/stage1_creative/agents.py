from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class BanditAgent(ABC):
    @abstractmethod
    def select_action(self, context: np.ndarray) -> int:
        pass

    @abstractmethod
    def update(self, context: np.ndarray, action: int, reward: float) -> None:
        pass

    @abstractmethod
    def get_name(self) -> str:
        pass


class EpsilonGreedyAgent(BanditAgent):
    def __init__(self, n_actions: int, epsilon: float = 0.1):
        self.n_actions = n_actions
        self.epsilon = epsilon
        self.counts = np.zeros(n_actions)
        self.values = np.zeros(n_actions)

    def select_action(self, context: np.ndarray) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.values))

    def update(self, context: np.ndarray, action: int, reward: float) -> None:
        self.counts[action] += 1
        self.values[action] += (reward - self.values[action]) / self.counts[action]

    def get_name(self) -> str:
        return f"EpsilonGreedy(ε={self.epsilon})"


class UCBAgent(BanditAgent):
    def __init__(self, n_actions: int, c: float = 2.0):
        self.n_actions = n_actions
        self.c = c
        self.counts = np.zeros(n_actions)
        self.values = np.zeros(n_actions)
        self.total_count = 0

    def select_action(self, context: np.ndarray) -> int:
        # 优先探索未选过的 arm
        unvisited = np.where(self.counts == 0)[0]
        if len(unvisited) > 0:
            return int(unvisited[0])
        ucb_values = self.values + self.c * np.sqrt(
            np.log(self.total_count) / self.counts
        )
        return int(np.argmax(ucb_values))

    def update(self, context: np.ndarray, action: int, reward: float) -> None:
        self.counts[action] += 1
        self.total_count += 1
        self.values[action] += (reward - self.values[action]) / self.counts[action]

    def get_name(self) -> str:
        return f"UCB(c={self.c})"


class LinUCBAgent(BanditAgent):
    def __init__(self, n_actions: int, alpha: float = 1.0, n_features: int = 16):
        self.n_actions = n_actions
        self.alpha = alpha
        self.n_features = n_features
        self.A = np.array([np.eye(n_features) for _ in range(n_actions)])
        self.b = np.zeros((n_actions, n_features))

    def select_action(self, context: np.ndarray) -> int:
        p_values = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            p_values[a] = theta @ context + self.alpha * np.sqrt(
                context @ A_inv @ context
            )
        return int(np.argmax(p_values))

    def update(self, context: np.ndarray, action: int, reward: float) -> None:
        self.A[action] += np.outer(context, context)
        self.b[action] += reward * context

    def get_name(self) -> str:
        return f"LinUCB(α={self.alpha})"


class NeuralBanditAgent(BanditAgent):
    def __init__(
        self,
        n_features: int = 16,
        n_actions: int = 20,
        epsilon: float = 0.1,
        lr: float = 0.001,
    ):
        self.n_actions = n_actions
        self.epsilon = epsilon
        self.initial_epsilon = epsilon
        self.step_count = 0

        self.network = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.buffer: list[tuple[np.ndarray, int, float]] = []
        self.max_buffer_size = 10000

    def select_action(self, context: np.ndarray) -> int:
        current_eps = self.initial_epsilon * (0.995 ** (self.step_count // 100))
        if np.random.random() < current_eps:
            return np.random.randint(self.n_actions)
        with torch.no_grad():
            x = torch.FloatTensor(context).unsqueeze(0)
            q_values = self.network(x)
        return int(q_values.argmax(dim=1).item())

    def update(self, context: np.ndarray, action: int, reward: float) -> None:
        self.buffer.append((context.copy(), action, reward))
        if len(self.buffer) > self.max_buffer_size:
            self.buffer.pop(0)
        self.step_count += 1

        if self.step_count % 100 == 0 and len(self.buffer) >= 64:
            self._train_batch()

    def _train_batch(self) -> None:
        indices = np.random.choice(len(self.buffer), size=64, replace=False)
        contexts = torch.FloatTensor(np.array([self.buffer[i][0] for i in indices]))
        actions = [self.buffer[i][1] for i in indices]
        rewards = torch.FloatTensor([self.buffer[i][2] for i in indices])

        for _ in range(10):
            predictions = self.network(contexts)
            targets = predictions.detach().clone()
            for j, a in enumerate(actions):
                targets[j, a] = rewards[j]
            loss = self.loss_fn(predictions, targets)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def get_name(self) -> str:
        return "NeuralBandit"
