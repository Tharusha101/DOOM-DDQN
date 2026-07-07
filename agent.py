"""DQN agent: epsilon-greedy policy, Double-DQN learning, target sync."""

import random

import torch
import torch.nn as nn

import config as C
from model import DuelingDQN, ReplayBuffer


class DQNAgent:
    def __init__(self, n_actions: int, device: str = "cpu") -> None:
        self.n_actions = n_actions
        self.device = torch.device(device)

        self.policy_net = DuelingDQN(n_actions).to(self.device)
        self.target_net = DuelingDQN(n_actions).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(
            self.policy_net.parameters(), lr=C.LEARNING_RATE
        )
        self.replay = ReplayBuffer()
        self.loss_fn = nn.SmoothL1Loss()
        self.step_count = 0

    # ------------------------------------------------------------- policy --
    def epsilon(self) -> float:
        frac = min(1.0, self.step_count / C.EPS_DECAY_STEPS)
        return C.EPS_START + frac * (C.EPS_END - C.EPS_START)

    @torch.no_grad()
    def act(self, state: torch.Tensor, greedy: bool = False) -> int:
        if not greedy and random.random() < self.epsilon():
            return random.randrange(self.n_actions)
        q = self.policy_net(state.unsqueeze(0).to(self.device))
        return int(q.argmax(dim=1).item())

    # ------------------------------------------------------------ learning --
    def learn(self) -> float | None:
        if len(self.replay) < C.BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(
            C.BATCH_SIZE
        )
        states = states.to(self.device)
        next_states = next_states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        dones = dones.to(self.device)

        q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: policy net picks the action, target net scores it.
            best_next = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            q_next = self.target_net(next_states).gather(1, best_next).squeeze(1)
            target = rewards + C.DISCOUNT * q_next * (1.0 - dones)

        loss = self.loss_fn(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        self.step_count += 1
        if self.step_count % C.TARGET_SYNC_EVERY == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    # --------------------------------------------------------------- io ----
    def save(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model": self.policy_net.state_dict(), "steps": self.step_count},
            path,
        )

    def load(self, path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            self.policy_net.load_state_dict(ckpt["model"])
            self.step_count = int(ckpt.get("steps", 0))
        else:  # legacy checkpoint: raw state_dict
            self.policy_net.load_state_dict(ckpt)
        self.target_net.load_state_dict(self.policy_net.state_dict())
