"""Train a DQN to play Doom. Usage: python train.py [--epochs N]"""

import argparse
import csv
import time

import numpy as np
import torch

import config as C
from agent import DQNAgent
from doom_env import FrameStack, action_space, make_game, preprocess
from plot import plot_training_curve


def _mean(xs) -> float:
    """Mean that tolerates an empty epoch (no finished episode) without a warning."""
    return float(np.mean(xs)) if len(xs) else float("nan")


def run_test_episodes(game, agent, actions, n_episodes: int) -> float:
    """Greedy evaluation; returns mean episode reward."""
    scores = []
    stack = FrameStack()
    for _ in range(n_episodes):
        game.new_episode()
        state = stack.reset(preprocess(game.get_state().screen_buffer))
        while not game.is_episode_finished():
            a = agent.act(state, greedy=True)
            game.make_action(actions[a], C.FRAME_REPEAT)
            if game.get_state() is not None:
                state = stack.push(preprocess(game.get_state().screen_buffer))
        scores.append(game.get_total_reward())
    return float(np.mean(scores))


def train(epochs: int, resume: bool = False) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    game = make_game(visible=False)
    actions = action_space(game)
    agent = DQNAgent(n_actions=len(actions), device=device)
    if resume and C.MODEL_PATH.exists():
        agent.load(C.MODEL_PATH)
        print(f"resumed from {C.MODEL_PATH} at step {agent.step_count}")
    stack = FrameStack()

    print(f"scenario={C.SCENARIO}  actions={len(actions)}  device={device}")
    t0 = time.time()

    # Per-epoch metrics stream to CSV as we go, so an interrupted run still
    # leaves a plottable log (plot.py reads this same file).
    log_file = open(C.LOG_PATH, "w", newline="")
    logger = csv.writer(log_file)
    logger.writerow(["epoch", "train_reward", "test_reward", "epsilon", "loss"])

    for epoch in range(1, epochs + 1):
        game.new_episode()
        state = stack.reset(preprocess(game.get_state().screen_buffer))
        train_scores, losses = [], []

        for _ in range(C.LEARNING_STEPS_PER_EPOCH):
            a = agent.act(state)
            reward = game.make_action(actions[a], C.FRAME_REPEAT)
            done = game.is_episode_finished()

            if done:
                next_state = torch.zeros_like(state)
            else:
                next_state = stack.push(
                    preprocess(game.get_state().screen_buffer)
                )

            agent.replay.push(
                state, a, reward * C.REWARD_SCALE, next_state, float(done)
            )
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)

            if done:
                train_scores.append(game.get_total_reward())
                game.new_episode()
                state = stack.reset(preprocess(game.get_state().screen_buffer))
            else:
                state = next_state

        test_mean = run_test_episodes(
            game, agent, actions, C.TEST_EPISODES_PER_EPOCH
        )
        train_mean, loss_mean, eps = _mean(train_scores), _mean(losses), agent.epsilon()
        agent.save(C.MODEL_PATH)
        logger.writerow([epoch, f"{train_mean:.2f}", f"{test_mean:.2f}",
                         f"{eps:.4f}", f"{loss_mean:.4f}"])
        log_file.flush()
        print(
            f"epoch {epoch:>2}/{epochs} | "
            f"train reward {train_mean:>7.1f} | "
            f"test reward {test_mean:>7.1f} | "
            f"eps {eps:.2f} | "
            f"loss {loss_mean:.3f} | "
            f"{time.time() - t0:.0f}s elapsed"
        )

    game.close()
    log_file.close()
    print(f"done. model saved to {C.MODEL_PATH}")

    curve = plot_training_curve()
    print(f"training curve saved to {curve}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    parser.add_argument("--resume", action="store_true",
                        help="continue from the saved checkpoint")
    args = parser.parse_args()
    train(args.epochs, resume=args.resume)
