"""Thin wrapper around ViZDoom: setup, preprocessing, action space."""

from itertools import product

import numpy as np
import torch
import torch.nn.functional as F
import vizdoom as vzd

import config as C


def make_game(visible: bool = False) -> vzd.DoomGame:
    """Create and init a DoomGame for the configured scenario."""
    game = vzd.DoomGame()
    game.load_config(f"{vzd.scenarios_path}/{C.SCENARIO}.cfg")
    if C.DOOM_WAD_PATH:
        game.set_doom_game_path(C.DOOM_WAD_PATH)
    game.set_window_visible(visible)
    game.set_mode(vzd.Mode.PLAYER)
    game.set_screen_format(vzd.ScreenFormat.GRAY8)
    game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    game.init()
    return game


def action_space(game: vzd.DoomGame) -> list[list[int]]:
    """All button combinations, e.g. 3 buttons -> 8 discrete actions."""
    n = game.get_available_buttons_size()
    return [list(a) for a in product([0, 1], repeat=n)]


def preprocess(frame: np.ndarray) -> torch.Tensor:
    """GRAY8 (H, W) uint8 -> float32 tensor (1, FRAME_H, FRAME_W) in [0, 1]."""
    t = torch.from_numpy(frame).float().unsqueeze(0).unsqueeze(0) / 255.0
    t = F.interpolate(
        t, size=(C.FRAME_HEIGHT, C.FRAME_WIDTH),
        mode="bilinear", align_corners=False,
    )
    return t.squeeze(0)  # (1, H, W)


class FrameStack:
    """Maintains the last FRAME_STACK frames as CNN channels."""

    def __init__(self) -> None:
        self.frames: list[torch.Tensor] = []

    def reset(self, frame: torch.Tensor) -> torch.Tensor:
        self.frames = [frame] * C.FRAME_STACK
        return self.state()

    def push(self, frame: torch.Tensor) -> torch.Tensor:
        self.frames = (self.frames + [frame])[-C.FRAME_STACK :]
        return self.state()

    def state(self) -> torch.Tensor:
        return torch.cat(self.frames, dim=0)  # (FRAME_STACK, H, W)
