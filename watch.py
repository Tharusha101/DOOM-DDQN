"""Watch the trained agent play. Records a GIF; opens a window with --window.

Usage:
    python watch.py                 # headless, saves demo GIF
    python watch.py --window        # live real-time window (needs a display)
    python watch.py --window --episodes 5
"""

import argparse
import os

# Anaconda often ships a second OpenMP runtime alongside torch's; allow both so
# the process doesn't abort. Set before torch/vizdoom import to take effect.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import vizdoom as vzd
from PIL import Image

import config as C
from agent import DQNAgent
from doom_env import FrameStack, action_space, preprocess


def make_render_game(visible: bool) -> vzd.DoomGame:
    """Game with full-color frames for recording, same logic as training."""
    game = vzd.DoomGame()
    game.load_config(f"{vzd.scenarios_path}/{C.SCENARIO}.cfg")
    if C.DOOM_WAD_PATH:
        game.set_doom_game_path(C.DOOM_WAD_PATH)
    game.set_window_visible(visible)
    # Watching: real-time playback (ASYNC) in a bigger window so it's pleasant to
    # watch. Recording: fast-as-possible (PLAYER) at the small GIF resolution.
    game.set_mode(vzd.Mode.ASYNC_PLAYER if visible else vzd.Mode.PLAYER)
    game.set_screen_format(vzd.ScreenFormat.RGB24)  # color for the GIF
    game.set_screen_resolution(
        vzd.ScreenResolution.RES_640X480 if visible
        else vzd.ScreenResolution.RES_320X240
    )
    game.init()
    return game


def to_gray(frame_rgb: np.ndarray) -> np.ndarray:
    return np.dot(frame_rgb[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)


def main(episodes: int, window: bool) -> None:
    game = make_render_game(visible=window)
    actions = action_space(game)
    agent = DQNAgent(n_actions=len(actions))
    agent.load(C.MODEL_PATH)

    frames: list[Image.Image] = []
    stack = FrameStack()
    scores = []

    for ep in range(1, episodes + 1):
        game.new_episode()
        rgb = game.get_state().screen_buffer
        state = stack.reset(preprocess(to_gray(rgb)))
        while not game.is_episode_finished():
            frames.append(Image.fromarray(rgb))
            a = agent.act(state, greedy=True)
            game.make_action(actions[a], C.FRAME_REPEAT)
            if game.get_state() is not None:
                rgb = game.get_state().screen_buffer
                state = stack.push(preprocess(to_gray(rgb)))
        scores.append(game.get_total_reward())
        print(f"episode {ep}: reward {scores[-1]:.0f}")

    game.close()
    print(f"mean reward over {episodes} episodes: {np.mean(scores):.1f}")

    # Headless run = record the demo GIF. Windowed run = just watch; don't
    # clobber the curated GIF with a throwaway viewing session.
    if frames and not window:
        frames[0].save(
            C.GIF_PATH,
            save_all=True,
            append_images=frames[1:],
            duration=120,  # ms per (repeated) action frame
            loop=0,
        )
        print(f"gameplay GIF saved to {C.GIF_PATH}")
    elif window:
        print("(windowed watch — GIF not overwritten)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--window", action="store_true")
    args = parser.parse_args()
    with torch.no_grad():
        main(args.episodes, args.window)
