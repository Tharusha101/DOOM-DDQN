"""Central configuration for Doom DQN training."""

from pathlib import Path

# ---------------------------------------------------------------- scenario --
# Any .cfg inside vizdoom/scenarios works. Recommended progression:
#   "basic"             -> monster on far wall, learn to aim + shoot (minutes on CPU)
#   "defend_the_center" -> 360° turret defense, melee monsters (an hour-ish on CPU)
#   "deadly_corridor"   -> navigate corridor past enemies (needs GPU + patience)
#   "doom"              -> real E1M1; requires original DOOM.WAD (see README)
SCENARIO = "defend_the_center"

# Path to original DOOM.WAD if you have it (only needed for SCENARIO="doom").
DOOM_WAD_PATH: str | None = None

# --------------------------------------------------- per-scenario tuning --
# Reward magnitudes and useful horizons differ per scenario, so a few knobs are
# scenario-dependent. REWARD_SCALE keeps the Q-targets ~O(1) — get it wrong and
# learning stalls or diverges:
#   basic             raw rewards ~[-12, +100]/step -> scale down hard (0.01)
#   defend_the_center +1/kill, -1/death (already O(1)) -> leave as-is  (1.0)
#   health_gathering  +1 per tic survived (huge sums) -> scale down    (0.01)
# frame_stack >= 3 lets the CNN perceive motion — essential once enemies move.
# frame_repeat is the tics each action is held: 12 is fine for a static target,
# but moving melee demons need finer control (~4) so the agent can correct its
# aim mid-turn. eps_decay stretches exploration to ~half the run.
#                     (f_stack, f_repeat, discount, rwd_scale, epochs, eps_decay)
_TUNING = {
    "basic":             (1, 12, 0.95, 0.01, 20,  20_000),
    "defend_the_center": (4,  4, 0.99, 1.0,  100, 50_000),
    "defend_the_line":   (4,  4, 0.99, 1.0,  80,  50_000),
    "health_gathering":  (4,  4, 0.99, 0.01, 60,  40_000),
    "deadly_corridor":   (4,  4, 0.99, 0.01, 80,  50_000),
}
(_FRAME_STACK, _FRAME_REPEAT, _DISCOUNT, _REWARD_SCALE,
 _EPOCHS, _EPS_DECAY) = _TUNING.get(
    SCENARIO, (4, 4, 0.99, 1.0, 60, 40_000)  # default for an unlisted scenario
)

# ------------------------------------------------------------ preprocessing --
FRAME_HEIGHT = 30          # downsampled frame size fed to the CNN
FRAME_WIDTH = 45
FRAME_REPEAT = _FRAME_REPEAT  # tics each action is held (per-scenario)
FRAME_STACK = _FRAME_STACK # frames stacked as CNN channels (motion perception)

# ----------------------------------------------------------------- training --
EPOCHS = _EPOCHS            # one epoch = LEARNING_STEPS_PER_EPOCH env steps
LEARNING_STEPS_PER_EPOCH = 2500
BATCH_SIZE = 64
REPLAY_CAPACITY = 10_000
LEARNING_RATE = 2.5e-4
DISCOUNT = _DISCOUNT        # longer-survival scenarios want a longer horizon
REWARD_SCALE = _REWARD_SCALE  # per-scenario; see the tuning table above
TARGET_SYNC_EVERY = 500   # steps between target-network syncs

# epsilon-greedy exploration schedule (linear decay)
EPS_START = 1.0
EPS_END = 0.1
EPS_DECAY_STEPS = _EPS_DECAY  # per-scenario; ~half the run

# ---------------------------------------------------------------- evaluation --
TEST_EPISODES_PER_EPOCH = 10

# -------------------------------------------------------------------- paths --
ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / f"dqn_{SCENARIO}.pth"
GIF_PATH = ROOT / f"demo_{SCENARIO}.gif"
LOG_PATH = ROOT / f"training_log_{SCENARIO}.csv"      # per-epoch metrics
CURVE_PATH = ROOT / f"training_curve_{SCENARIO}.png"  # reward/loss plot
