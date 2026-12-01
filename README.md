# MicroRTS in Rust

A native Rust port of the MicroRTS rules used by the WCCI 2026 organizer's
Java engine, with Python reinforcement-learning interfaces. Training and
simulation run in Rust without a JVM. Java is used as an independent test
reference and as the competition deployment host.

The compatibility target is [drchangliu/MicroRTS at
`9826cc3fff5257e68d04498101d355efb4922d62`](https://github.com/drchangliu/MicroRTS/tree/9826cc3fff5257e68d04498101d355efb4922d62):
**unit table version 2, cancel-both movement conflicts, full observation**.
This is an independent port of Santiago Ontañón and the MicroRTS contributors'
work, with no implied affiliation or endorsement. The engine and copied maps
are GPL-3.0; see [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).

## What is compatible

`crates/microrts` implements the game itself: all seven unit types, the original
unit IDs and map layouts, movement, harvesting, resource returns, construction,
training, ranged attacks, pending orders, resource reservations, and elimination.
It preserves Java's ordered action execution, including ready actions by units
killed earlier on that tick. It does not substitute Relay's timings or rules.

Both players choose on the same state. Their actions are converted before
either is issued; then player 0 is issued, player 1 is issued, and one cycle
executes. This matches the competition decision boundary. The historical JNI
self-play wrapper converts player 1 after issuing player 0; that different
wrapper path is not the competition target.

The bundled maps are unchanged copies from the pinned organizer repository:
8×8 `basesWorkers8x8`, 16×16 `basesWorkers16x16`, 32×32 `basesWorkers32x32A`,
and 64×64 `GardenOfWar`. Episode caps are respectively 1,500, 3,000, 5,000,
and 8,000 cycles in the [checked tournament runner](https://github.com/drchangliu/MicroRTS/blob/9826cc3fff5257e68d04498101d355efb4922d62/tournament/run_tournament.py).
The environment separates elimination from time-limit truncation.

Compatibility evidence is from **two independent engines**, Rust and Java:

- 24 seeded trajectories totaling 100,170 ticks across all four maps and both
  GridNet and RAI view formats, checked every tick through elimination or each
  map's full cap.
- 58 targeted differential checks cover lethal simultaneous combat, completion
  ordering, contested movement and spawning, resource depletion, production
  budgets and timings, illegal-action replacement durations, moving-target
  attack masks, walls, rectangular maps, RAI byte conversion, and the reservation
  and wait-duration effects of unavailable orders.
- The unchanged published RAISocketAI checkpoint completed eight side-swapped
  8×8 matches against random, WorkerRush, LightRush, and HeavyRush. Both engines
  matched on every state, observation, mask, and sampled policy decision.
- A small policy trained for 6,000 ticks using only Rust was exported to a
  self-contained Java `AI`. All eight completed matches against WorkerRush,
  covering both seats on all four maps, matched decisions and state every tick.
  Maximum sampled logit difference was `1.20e-7`, with masked probability
  difference below `6e-8`. The export passes the organizer's submission validator.

Reports and frozen artifacts:
[validation manifest](benchmarks/competition-validation.json),
[seeded trajectories](benchmarks/competition-native-parity.json),
[targeted checks and review regressions](benchmarks/competition-review-fixes.json),
[RAISocketAI](benchmarks/competition-native-rai.json),
[Rust-trained Java transfer](benchmarks/competition-native-trained.json),
[training report](benchmarks/rust-trained/training.json),
[checkpoint](benchmarks/rust-trained/model.pt), and
[exported agent](benchmarks/rust-trained/rust-trained/Agent.java).
The small trained policy loses to WorkerRush in both engines; it demonstrates
deployment compatibility, not competitive playing strength. Eight RAI matches
are a correctness smoke test, not a statistically reliable strength estimate.

The post-review validation reran all 58 targeted checks and eight seeded
trajectories totaling 11,370 ticks against Java. It also replayed all 40 strong
opponent matches in Rust with unchanged hashes. Snapshot loading rejects pending
movement or production outside the map before changing the current match.

The stronger-opponent comparison is recorded separately in
[RAISocketAI vs Mayari and TMA](benchmarks/competition-rai-vs-mayari-tma.json).
It uses ten policy seeds and both seats against each opponent on the competition
8×8 map, with a 1,500-tick cap. Both engines recorded **17–3–0 against Mayari**
and **13–2–5 against TMA** in wins, losses, and draws. All 40 paired matches
matched for all 32,694 ticks, including outcomes, termination flags, episode
lengths, observations, masks, and ordered state. All five TMA draws reached the
time limit. RAI chooses independently from each engine's
observations; its action conversion, every state, both views and masks, and
episode outcomes are compared. The opponent's Java implementation supplies
the same commands to both engines, so opponent timing does not confound the
simulator comparison. This does not require a Rust port of Mayari or TMA.

Mayari also constructs temporary workers during `getAction`, consuming Java's
global unit IDs without adding units to the game. The adapter records that
pre-issue allocation delta and reserves the same IDs in Rust. It asserts that
the opponent leaves the live game state unchanged during its decision, then
compares the complete post-tick state and allocator. No post-tick Java state
is copied into Rust. The compressed input traces can be replayed entirely in
Rust using `competition_policy_eval.verify_replays`.

## Install and train

Use Rust and Python 3.12. Java is unnecessary for training.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[policy,test]'
cargo test --workspace
.venv/bin/python -m pytest -q
.venv/bin/python -m micro_rts_rs.train_competition --ticks 6000 --output .cache/rust-trained
```

The last command trains a small spatial actor with both seats active and exports
`model.pt`, a training report, and `rust-trained/Agent.java` plus `metadata.json`.
Its short policy-gradient run uses zero-sum material shaping as well as terminal
rewards. The environment itself returns sparse `+1/-1/0` rewards.

```python
from micro_rts_rs import MicroRTSEnv

env = MicroRTSEnv()  # bundled original 8×8 competition map
observations, info = env.reset(seed=7)
while env.agents:
    actions = {
        player: env.action_space(player).sample(mask=view["action_mask"])
        for player, view in observations.items()
    }
    observations, rewards, terminated, truncated, info = env.step(actions)
```

The action grid has shape `(cells, 7)` and factors `[6, 4, 4, 4, 4, 7, 49]`.
Observations contain a player-relative 29-channel board, source and factor
masks, visible resources, and tick. Coordinates and feature planes are never
rotated when switching seats. Factors are marginal legality masks; resource
and destination conflicts between units are handled by the engine's action
conversion and resolution, as in Java.

For search, exact snapshots, and published-policy inference:

```python
from micro_rts_rs import NativeMicroRTS
from micro_rts_rs.competition import verify_native_replay

match = NativeMicroRTS(record_replay=True)
match.step([[], []])  # one tick; omitted idle units wait
branch = match.clone()
state = match.snapshot()  # Java-compatible ordered state plus nextUnitId
assert verify_native_replay(match.replay_json())[0] == 1
```

`NativeMicroRTS(rai=True)` provides RAI's distinct reservation and attack-mask
semantics. Its published small-map policy input adapter currently targets 8×8,
centered in 16×16 wall padding. The simulator and raw RAI views support all four
map sizes. `CoreMicroRTSBatch` in `micro_rts_rs._native` exposes batched joint
stepping and indexed resets; see [the batch tests](tests/test_competition.py).
Finished slots require an explicit reset, and an invalid slot leaves the
entire batch unchanged. The Rust `Game` is cloneable and has no Python or Java
dependency.

## Reproduce the engine comparisons

Use JDK 17 or newer. Both Java and javac must be on your path. The tools compile
the organizer's actual source into a content-addressed build directory and
reject different engine or RAI wrapper revisions. They launch a separate Java
process; they do not embed a JVM in Python.

```sh
git clone https://github.com/drchangliu/MicroRTS.git .cache/wcci-engine
git -C .cache/wcci-engine checkout 9826cc3fff5257e68d04498101d355efb4922d62
git clone https://github.com/sgoodfriend/rl-algo-impls.git .cache/rai
git -C .cache/rai checkout edc4fac96e794de34b253b9375d9bf0815a36b56

.venv/bin/python -m micro_rts_rs.competition --engine .cache/wcci-engine --rai-checkout .cache/rai --ticks 8000 --seeds 3 --output .cache/native-parity.json
.venv/bin/python -m micro_rts_rs.portable_verify --engine .cache/wcci-engine --rai-checkout .cache/rai --checkpoint benchmarks/rust-trained/model.pt --output .cache/trained-transfer.json
.venv/bin/python -m micro_rts_rs.competition_benchmark --engine .cache/wcci-engine --rai-checkout .cache/rai --checkpoint benchmarks/rust-trained/model.pt --output .cache/throughput.json
```

For the published RAI model, install Git LFS and fetch its checkpoint from the
pinned checkout. Its SHA-256 is
`20b7c8520b8532d469a585a8c390edb096fc1d63a4379570c7518302adc967e9`.

```sh
git -C .cache/rai lfs pull --include="rai_microrts_saved_models/ppo-Microrts-A6000-finetuned-coac-mayari-S1-best/model.pth"
.venv/bin/python -m micro_rts_rs.competition_policy_eval --engine .cache/wcci-engine --rai-checkout .cache/rai --checkpoint .cache/rai/rai_microrts_saved_models/ppo-Microrts-A6000-finetuned-coac-mayari-S1-best/model.pth --seeds 1 --output .cache/rai-transfer.json
```

Mayari uses the organizer checkout's bundled JAR. For TMA, use the pinned
submission source; the build uses `strategiesV2` and removes its unused obsolete
package import only from a temporary copy.

```sh
git clone https://github.com/MazzaAlessandro/TMA.git .cache/tma
git -C .cache/tma checkout 7eee64e20deceaa19a65d06b7935a7c1ec7cffa6
.venv/bin/python -m micro_rts_rs.competition_policy_eval --engine .cache/wcci-engine --rai-checkout .cache/rai --checkpoint .cache/rai/rai_microrts_saved_models/ppo-Microrts-A6000-finetuned-coac-mayari-S1-best/model.pth --tma-source .cache/tma --bots mayari tma --seeds 10 --output .cache/rai-strong-transfer.json
```

## Performance and limits

The measured 8×8 WorkerRush replay reached about **5.6 million native ticks/s**
versus **3.3 million Java ticks/s**, approximately **1.7× faster**, excluding
policy inference, observations, masks, and transport. The Python path including
raw views and JSON action submission measured about 185,000 ticks/s. Two-seat
small-policy inference plus Rust stepping measured about 3,500 ticks/s.
See [the timing method and samples](benchmarks/competition-throughput.json).
These are one machine's measurements on one replay, not a universal speedup.

The validated profile is deterministic UTT v2, cancel-both, full observation.
Other balance versions, random/alternating conflicts, and partial observation
are outside this port's current compatibility claim. Malformed API input is
rejected explicitly; arbitrary broken Java agents' error behavior is not a
compatibility target. IDs are local to a match and reset with it, equivalent
to starting a fresh Java competition match. Loading a Java snapshot preserves
its allocator value.

The generated small policy needs no PyTorch, process spawning, sockets, or
third-party Java inference library. Arbitrary PyTorch architectures still need
an appropriate Java inference implementation or an organizer-approved runtime.
The informal non-LLM section's final rules and engine revision remain the
organizer's decision; passing the published validator is not acceptance of an
entry. [Submission guide](https://drchangliu.github.io/MicroRTS/submit.html)

## Earlier Relay experiments

The original `RelayEnv` and `crates/sim` remain available. Relay is a separate
MicroRTS-inspired game with scouts, different timings, and a central economic
relay. The old evaluation command's `--engine native` still means **Relay**.
Use `MicroRTSEnv` / `NativeMicroRTS` for competition-compatible Rust MicroRTS.
Earlier Java-client parity reports compare two transports connected to Java;
they are separate from the independent-engine evidence above. Their commands
and historical transfer results are retained in [Relay history](docs/relay-history.md).
