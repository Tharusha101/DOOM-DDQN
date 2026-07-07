# DOOM-DDQN

A dueling **Double-DQN** that learns to play the real *Doom* (1993) engine
**from raw screen pixels only** — no game-state cheats, no hand-coded rules.
It sees the framebuffer, picks actions, and learns what "good" looks like from
the reward alone.

<p align="center">
  <img src="media/demo.gif" width="480" alt="Trained agent playing ViZDoom defend_the_center — turning to face and shoot demons closing in from 360°"><br>
  <em>Trained agent on <code>defend_the_center</code>: a turret holding the middle of the arena,
  pivoting to face demons and firing — ~5 kills per life, learned entirely from pixels.</em>
</p>

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![ViZDoom](https://img.shields.io/badge/env-ViZDoom-8b0000)
![License](https://img.shields.io/badge/license-MIT-green)

Built on [ViZDoom](https://vizdoom.farama.org/), which runs the actual 1993
engine headless and exposes the framebuffer to Python.

## Watch it learn

<p align="center">
  <img src="media/training_curve.png" width="640" alt="Training curve: episode reward climbing from ~1 to ~5, and TD loss rising then falling"><br>
</p>

The curve tells the whole story of a value-based agent finding its feet:

- **Reward** (top) climbs from flailing (~1) to a competent ~4–5 kills/life,
  peaking at 6.5 — noisy, because it's `argmax` over a moving Q-function, but
  unmistakably up.
- **TD loss** (bottom) *rises* before it falls. That hump isn't instability: as
  the agent discovers that kills have value, its Q-estimates inflate from ~0
  toward their true magnitude, so the temporal-difference error grows — then
  collapses as the target network catches up and values stabilize. The peak
  lands right where ε hits its floor and the policy starts exploiting.

## How it works

```
Doom engine ──► grayscale frame ──► downsample 45×30 ──► frame stack
                                                            │
        epsilon-greedy action ◄── dueling CNN (Q-values) ◄──┘
                │
        replay buffer ──► Double-DQN updates ──► target network sync
```

- **Dueling architecture** — separate value V(s) and advantage A(s,a) heads;
  learns "is this state good" independently of "which action is best".
- **Double DQN** — the policy net *picks* the next action, the target net
  *scores* it. Kills the Q-value overestimation that makes vanilla DQN unstable.
- **Frame stacking** — 4 stacked frames as CNN channels so the network can
  perceive motion (which way a demon is moving), not just position.
- **Frame repeat** — one decision every few tics; the agent doesn't need 35
  decisions per second to aim and shoot.
- **Experience replay + target network** — the standard DeepMind stability
  recipe: Huber loss, gradient clipping, periodic target sync.

## Setup

```bash
pip install vizdoom torch numpy pillow matplotlib
```

That's everything. ViZDoom ships the scenario WADs and freedoom assets — you do
**not** need to own Doom for the training scenarios.

> **Anaconda note:** you may see `OMP: Error #15` (duplicate OpenMP runtime from
> torch + conda). It's a warning, not a crash; the scripts already set
> `KMP_DUPLICATE_LIB_OK=TRUE` to keep it quiet.

## Usage

```bash
python train.py               # train on the scenario in config.py
python train.py --epochs 40   # longer run
python watch.py               # headless: greedy episodes + record a GIF
python watch.py --window      # live real-time game window (needs a display)
python plot.py                # re-render the training curve from the CSV log
```

A pre-trained `defend_the_center` model ships in `models/`, so you can watch it
play immediately after cloning:

```bash
python watch.py --window --episodes 5
```

Progress prints every epoch (train reward, test reward, epsilon, loss) and is
appended to `training_log_<scenario>.csv`, then plotted to
`training_curve_<scenario>.png` at the end. The CSV is flushed every epoch, so a
`Ctrl+C` mid-run still leaves you a plottable log. The model checkpoints to
`models/` every epoch, so interrupting is always safe.

## Scenario progression

Set `SCENARIO` in `config.py`:

| scenario            | task                                | CPU time to competence |
|---------------------|-------------------------------------|------------------------|
| `basic`             | aim & shoot one monster             | ~5 min                 |
| `defend_the_center` | 360° turret defense vs melee demons | ~1–2 h                 |
| `defend_the_line`   | harder wave defense                 | hours                  |
| `health_gathering`  | survive acid floor, grab medkits    | hours                  |
| `deadly_corridor`   | fight down a corridor               | GPU recommended        |
| `doom`              | actual E1M1                         | see below              |

Switching `SCENARIO` auto-selects sensible per-scenario hyperparameters — frame
stack, frame repeat, discount, reward scale, epochs, exploration schedule — from
a small table in `config.py`. Reward magnitudes differ wildly between scenarios
(`basic` pays ~±100/step, `defend_the_center` pays ~±1), and matching the reward
scale to each is the usual difference between "learns" and "won't budge".

## Honest expectations

- **`basic` trains in minutes on CPU** — test reward climbs from −300 (flailing)
  to +80–90 (walks up, lines the shot, fires once). Real learning from pixels,
  and very satisfying to watch.
- **`defend_the_center` is the showcase here** — a couple of CPU hours gets a
  genuinely competent turret defender (the GIF above). It's a real, moving-enemy
  task, not a toy.
- **Full E1M1 ("can it beat the game?") is a research problem.** Sparse rewards,
  long horizons, navigation, keys/doors. The 2017 ViZDoom AI competition agents
  used weeks of GPU time with curriculum learning and recurrent policies. This
  repo is the right foundation, not a weekend finish line. You'd also need the
  original `DOOM.WAD` (set `DOOM_WAD_PATH` in config; freedoom is a free stand-in).

## Files

```
config.py     hyperparameters, scenario selection + per-scenario tuning table
doom_env.py   engine setup, preprocessing, frame stack, action space
model.py      dueling CNN + replay buffer
agent.py      epsilon-greedy policy, Double-DQN learning, save/load
train.py      training loop with per-epoch greedy evaluation + CSV logging
plot.py       render the reward/loss training curve from the CSV log
watch.py      watch the trained agent live, or record a GIF
```

## Ideas to push further

- Prioritized experience replay (sample surprising transitions more often)
- n-step returns, or go full Rainbow
- PPO instead of DQN for the harder scenarios (see `stable-baselines3`, which
  has native ViZDoom examples)
- Reward shaping via `game.get_game_variable()` — damage dealt, kills, ammo
- Curriculum: raise `doom_skill` as the agent improves

## Acknowledgements

Built with [ViZDoom](https://github.com/Farama-Foundation/ViZDoom). Architecture
follows the DeepMind DQN line of work — [Mnih et al. 2015](https://www.nature.com/articles/nature14236),
[Double DQN (van Hasselt et al. 2016)](https://arxiv.org/abs/1509.06461),
and [Dueling DQN (Wang et al. 2016)](https://arxiv.org/abs/1511.06581).

## License

[MIT](LICENSE)
