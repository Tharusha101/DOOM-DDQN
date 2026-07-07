"""Dueling DQN network and experience replay buffer."""

import random
from collections import deque

import torch
import torch.nn as nn

import config as C


class DuelingDQN(nn.Module):
    """Small dueling CNN sized for 30x45 inputs — fast enough for CPU."""

    def __init__(self, n_actions: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(C.FRAME_STACK, 8, kernel_size=6, stride=3),  # -> 8 x 9 x 14
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=3, stride=2),             # -> 16 x 4 x 6
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.conv(
                torch.zeros(1, C.FRAME_STACK, C.FRAME_HEIGHT, C.FRAME_WIDTH)
            ).shape[1]

        self.value = nn.Sequential(
            nn.Linear(n_flat, 128), nn.ReLU(inplace=True), nn.Linear(128, 1)
        )
        self.advantage = nn.Sequential(
            nn.Linear(n_flat, 128), nn.ReLU(inplace=True), nn.Linear(128, n_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x)
        v = self.value(z)
        a = self.advantage(z)
        return v + a - a.mean(dim=1, keepdim=True)


class ReplayBuffer:
    """Uniform experience replay."""

    def __init__(self, capacity: int = C.REPLAY_CAPACITY) -> None:
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.stack(states),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.stack(next_states),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)
