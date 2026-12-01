# Historical Relay and Java-client experiments

These experiments predate the competition-compatible native MicroRTS engine.
Their `--engine native` option means Relay. Client-parity results below compare two clients of Java and do not establish native simulator parity. For current native-engine validation, see [the main README](../README.md).

# Relay, a MicroRTS-inspired Rust benchmark

Relay is an independent, Rust-native RTS environment inspired by Santiago
Ontañón’s MicroRTS. It supports reinforcement learning and strategic lookahead
with simultaneous orders, actions that take multiple ticks, and optional fog
of war. [Original MicroRTS project](https://github.com/Farama-Foundation/MicroRTS)

## Relationship to MicroRTS

- **Relay (`--engine native`)** runs this repository’s Rust simulator. The
  original Relay map shares the 8×8 base-and-worker opening with MicroRTS and
  uses Relay’s own terrain, unit stats, action timings, and scout production.
  Holding the center uncontested earns credits every eight ticks.
- **MicroRTS (`--engine java`)** runs the pinned upstream Java engine in a
  separate process, using the original `basesWorkers8x8A` map. This is the
  reference for measurements on MicroRTS itself. The Python and Rust clients
  both execute the upstream Java rules. [Upstream 8×8 map](https://github.com/Farama-Foundation/MicroRTS/blob/676e52d34098a050a0f432b7d523f245f1352ca6/maps/8x8/basesWorkers8x8A.xml)
- **Checkpoint compatibility** lets the published MicroRTS-Py GridNet and
  RAISocketAI policies play both environments with the same weights. For
  Relay, the adapters translate observations and legal orders into the
  profiles those policies expect. Relay scores therefore measure transfer to
  Relay’s rules. [MicroRTS-Py](https://github.com/Farama-Foundation/MicroRTS-Py) ·
  [RAISocketAI](https://arxiv.org/abs/2402.08112)

## Competition compatibility target

The intended target is the informal non-LLM comparison at the 2026 IEEE WCCI
MicroRTS LLM Game AI Competition, based on the organizer discussion reported
by the project owner. The organizer's reference implementation is
`drchangliu/MicroRTS`. The configuration below was inspected at commit
`9826cc3fff5257e68d04498101d355efb4922d62` on November 22, 2026.
[Organizer repository](https://github.com/drchangliu/MicroRTS/tree/9826cc3fff5257e68d04498101d355efb4922d62)

- The checked configuration uses `UTT_version=2`, `conflict_policy=1`, and full
  observation. Earlier evaluations in this repository used the pinned Farama
  engine's default UTT version 1. Competition configuration validation remains
  pending. [Game configuration](https://github.com/drchangliu/MicroRTS/blob/9826cc3fff5257e68d04498101d355efb4922d62/resources/config.properties)
- The checked tournament runner lists 8×8, 16×16, 32×32, and 64×64 maps, with
  respective caps of 1,500, 3,000, 5,000, and 8,000 cycles. Its 8×8 map is
  `maps/8x8/basesWorkers8x8.xml`. The runner currently places a submission in
  player 0 against each reference opponent. [Tournament runner](https://github.com/drchangliu/MicroRTS/blob/9826cc3fff5257e68d04498101d355efb4922d62/tournament/run_tournament.py)
- Public submission metadata supports `model_provider: "none"`. The public
  rules explicitly include rule-based agents for comparison. Acceptance of
  pretrained neural models and their runtime dependencies in the informal
  section still needs the organizer's specific requirements.
  [Competition rules](https://drchangliu.github.io/MicroRTS/rules.html) ·
  [Submission guide](https://drchangliu.github.io/MicroRTS/submit.html)
- The submission entry point is a Java agent with a `UnitTypeTable`
  constructor and `getAction(int player, GameState gs)`. The published guide
  restricts process spawning and raw sockets, so the local evaluation bridge
  requires a different deployment arrangement for competition submission.
  The policy inference runtime must fit the organizer's permitted setup.
  [Submission requirements](https://drchangliu.github.io/MicroRTS/submit.html)

The public rules page describes an 8×8 game, while the checked runner includes
four map sizes. The organizer's selected commit, map list, and inference setup
for the informal section determine the final compatibility profile. The
existing client-parity report covers the pinned Farama reference and its 8×8
scenario. Validation against the WCCI fork remains pending.

## Run locally

Run these commands with Rust and Python 3.12 installed.

```sh
cargo test --workspace
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[policy,test]'
.venv/bin/python -m pytest -q
.venv/bin/python examples/train_self_play.py
cargo run --release -p micro-rts-sim --example throughput
```

The policy extra supplies PyTorch. Rust, the PettingZoo interface, and the
batched environment can also run with the base install.

```python
from micro_rts_rs import RelayEnv, verify_replay

env = RelayEnv(fog=True, record_replay=True)
views, info = env.reset(seed=7)
while env.agents:
    joint_orders = {
        agent: env.action_space(agent).sample(mask=views[agent]["action_mask"])
        for agent in env.agents
    }
    views, rewards, terminated, truncated, info = env.step(joint_orders)

ticks, final_state_hash = verify_replay(env.replay_json())
```

The Rust entry points are `Game::new`, `reset`, `observe`, `legal_actions`,
and `step`. Use `Game::clone` for search from trusted full states. A `Replay`
records joint orders and a state hash after each tick. Use the player view and
legal masks as the inputs for fog agents. Replays are for trusted evaluation.

## Rules and Python interface

Each joint step advances one tick. Idle units accept one order each, and busy
units retain their pending orders. Unavailable orders and omitted orders yield
a one-tick wait on an idle unit. The completion snapshot determines occupancy,
attack targets, and resource availability. Destinations must be clear both
when issued and when completed. If multiple moves or spawns claim the same
cell on a tick, every claimant fails. If simultaneous gathers exceed a deposit's
remaining ore, every claimant fails. A depleted deposit opens its cell.

Training debits credits on acceptance and refunds failed spawns or interrupted
training. Completions take effect even when the acting unit is killed that tick.
Attacks hit the opposing occupant of the targeted cell in the completion
snapshot, including a unit moving away on that tick. After deaths and spawns,
relay income is paid and the match checks elimination. Mutual elimination is
terminal with zero reward. A match still running at tick 512 truncates.

The channels of `board[y, x, :]` are listed in storage order.

```text
wall, relay, visible, relative owner, kind, HP, ore or cargo,
pending action, ticks until completion
```

Relative owners are 0 for empty or neutral, 1 for self, and 2 for opponent.
Kinds are empty, ore, base, worker, and scout in that order from 0. Pending
action codes start at 0 for idle, followed by move, gather, deposit, train
worker, train scout, and attack. `credits` lists own credits and then opposing
credits, with `-1` for hidden opposing credits. In fog, terrain and relay
locations are public, and every friendly unit reveals cells within Manhattan
distance 3. The simulator itself is deterministic. Reset seeds the Python
action spaces for reproducible sampling.

Each player submits 64 row-major integers. Choice 0 is wait. Choices 1–24
are six groups of four in the order move, gather, deposit, train worker, train
scout, and attack. Each group uses north, east, south, west. The source mask
marks idle owned units. `BatchedEnv(n)` accepts `(n, 2, 64)` joint actions and
returns observations with leading `(n, 2)` dimensions. Call `reset(index)` to
reset a finished slot before the next batch step.

## Evaluate the MicroRTS-Py GridNet checkpoint

The adapter uses the fully observed 29-channel profile from MicroRTS-Py
`91ae6f54c92d5f97abb34bcaff3013adc51cb687`. It projects the native unit and
action vocabulary into GridNet, with scout mapped to Light. Relay ownership
and player credits have no GridNet input channels. Actor inference runs on
8×8 boards. The 16×16 value head is loaded for checkpoint validation.

For native matches, pass the path to the published checkpoint. [agent_sota.pt](https://github.com/Farama-Foundation/MicroRTS-Py/blob/91ae6f54c92d5f97abb34bcaff3013adc51cb687/experiments/gym-microrts-static-files/agent_sota.pt)

```sh
.venv/bin/micro-rts-eval --engine native --checkpoint /path/to/agent_sota.pt
```

For both benchmarks, use a separate Python 3.9 environment and JDK 8. Set
`JAVA_HOME` to JDK 8 and put its `bin` directory first on `PATH`. The commands
below prepare the pinned reference checkout and build its Java jar.

```sh
mkdir -p .cache
git clone https://github.com/Farama-Foundation/MicroRTS-Py.git .cache/microrts-reference
git -C .cache/microrts-reference checkout --detach 91ae6f54c92d5f97abb34bcaff3013adc51cb687
git -C .cache/microrts-reference submodule update --init gym_microrts/microrts
(cd .cache/microrts-reference && bash build.sh)

uv venv --python 3.9 .cache/reference-env
uv pip install --python .cache/reference-env/bin/python -r requirements-reference.txt .
.cache/reference-env/bin/micro-rts-eval --engine both --reference .cache/microrts-reference --verify-upstream
```

Java runs in a separate headless process. The runner drives the pinned Java
self-play client and calls the upstream Python observation encoder. This
avoids loading the JVM into Python and reports a child-process failure as a
Python error. The parity check compares logits and masked probabilities on
16×16 Java observations before evaluation on the upstream 8×8 map.

Evaluation plays the checkpoint against a random legal-action opponent on
both sides for each seed, with seeds 7 and 11 by default. The native horizon
is 512 ticks and the upstream reference horizon is 2,000. The report includes
per-match outcomes, truncations, episode lengths, and end-to-end throughput.

### Initial verification run

The 16×16 actor parity check passed. With seeds 7 and 11 on an Apple M3 Max,
the checkpoint produced the following four-match results against the random
opponent.

- Relay recorded 1 win and 3 timeout draws, averaged 412 ticks per match,
  and ran at about 2,530 joint ticks per second including CPU inference.
- Java MicroRTS recorded 1 win, 1 loss, and 2 timeout draws, averaged 1,774
  ticks per match, and ran at about 2,410 joint ticks per second including CPU
  inference and communication with the Java process.

The Rust-only release benchmark reached about 10.5 million joint ticks per
second on its fixed opening and idle-order workload. These timings describe
the verification run, with different workloads and tick limits across checks.

## Evaluate RAISocketAI on the two 8×8 maps

The evaluator also supports the published `ppo-Microrts-A6000-finetuned-coac-mayari-S1-best`
DoubleCone checkpoint. This is the model RAISocketAI used on `basesWorkers8x8A`
in the 2023 competition. [Upstream model selection](https://arxiv.org/html/2402.08112#A1)

The adapter uses the 22-channel input and centers the 8×8 board in a 16×16
wall border. The Java reference uses the pinned upstream RAISocketAI
observation and action-mask code. Relay projects its own unit types and legal
orders into the policy's inputs, with scouts represented as Light units.
Both modes run the published actor on CPU with full observation and seeded
action sampling. The evaluator runs each turn to completion.

For the Java match, prepare the original Java checkout and jar as above.
Use a JDK 11 or newer in `JAVA_HOME` for the RAISocketAI source. The Python
3.12 environment from the local setup can evaluate both engines.

```sh
mkdir -p .cache
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/sgoodfriend/rl-algo-impls.git .cache/rai-source
GIT_LFS_SKIP_SMUDGE=1 git -C .cache/rai-source checkout --detach edc4fac96e794de34b253b9375d9bf0815a36b56
git -C .cache/rai-source lfs pull --include='rai_microrts_saved_models/ppo-Microrts-A6000-finetuned-coac-mayari-S1-best/model.pth' --exclude=''

.venv/bin/micro-rts-eval --policy raisocketai --engine both \
  --reference .cache/microrts-reference --rai-source .cache/rai-source \
  --seed 7 --seed 11 --seed 23 --seed 42 --seed 57
```

Add `--opponent gridnet` to use `agent_sota.pt` as the opponent. For a
native-only run, `--policy raisocketai --engine native --checkpoint /path/to/model.pth`
accepts the published weights directly. The loader verifies their SHA-256.

RAISocketAI won **10 of 10 matches on each engine** against the random legal-action
opponent and **10 of 10 on each engine** against the GridNet checkpoint. Each run
played seeds 7, 11, 23, 42, and 57 with both seat assignments. Against GridNet,
mean episode length was 211 ticks in Java and 76 in Relay. Each engine has its
own action timings. [Random opponent results](benchmarks/raisocketai-8x8.json) ·
[GridNet opponent results](benchmarks/raisocketai-vs-gridnet-8x8.json)

### Verify same-game client parity

Use `--engine java --java-client rust` to drive the upstream engine through
the `micro-rts-reference` Rust crate. The default `--java-client python` uses
the direct Python client. Rust code can use `JavaMatch` to start a configured
headless bridge and receive typed observations, masks, and match status.

The parity check starts independent Java processes on `basesWorkers8x8A`.
It compares the serialized game state, next unit ID, raw and encoded
observations, legal masks, and outcome at every tick. It first submits the
same orders to both clients, then lets RAISocketAI and the seeded opponent
choose independently through each client and compares their selected orders.

```sh
.venv/bin/micro-rts-eval --engine java --policy raisocketai \
  --reference .cache/microrts-reference --rai-source .cache/rai-source \
  --verify-client-parity --seed 7 --seed 11 --seed 23 --seed 42 --seed 57
```

The audit matched **4,830 frames** across five order replays and ten complete
RAISocketAI matches, covering both seats. These checks establish parity between
the two clients of the original engine. The separate Relay runs measure
policy transfer under Relay’s rules. [Parity report](benchmarks/microrts-java-client-parity-8x8.json)

### Stronger opponents

On the original Java 8×8 map, RAISocketAI went **20–0–0 against Mayari** and
**14–1–5 against TMA** in wins, losses, and draws. All five TMA draws reached
the 2,000-tick cap. Both bots used full observation and chose their actions
from the same game state as RAISocketAI before either side's orders were
issued. The evaluator allowed inference to finish each turn. It uses the
Mayari JAR bundled in the pinned Java checkout and the active V2 strategy
sources from the pinned TMA submission. Each match starts with a fresh bot.
[Mayari results](benchmarks/raisocketai-vs-mayari-8x8.json) ·
[TMA results](benchmarks/raisocketai-vs-tma-8x8.json)

Relay's **Scout Pressure** baseline uses the public player observation and
native legal-action masks. It funds scouts from ore, claims the relay, and
uses shortest paths to reach enemy units. RAISocketAI went **7–13–0**, and
GridNet went **0–20–0**. RAISocketAI won zero games in seat 0 and seven in
seat 1. In a separate diagnostic, rotating only the checkpoint's inputs by
180° and rotating its chosen orders back swapped the results to seven wins
in seat 0 and zero in seat 1. Scout Pressure's openings are rotationally
symmetric. The observed weakness is sensitive to the orientation seen by
the transferred policy.
[RAISocketAI results](benchmarks/raisocketai-vs-scout-pressure-8x8.json) ·
[GridNet calibration](benchmarks/gridnet-vs-scout-pressure-8x8.json)

The checkpoint is also orientation-sensitive on the original Java map. Both
opening observations and legal-action masks matched after a 180° rotation.
Even so, rotating the input and mapping the output back changed player 0’s
preferred opening worker move from west to north. With the same seeds and seat
assignments, RAISocketAI’s record against TMA went from **14–1–5** to **6–10–4**.
Against Mayari it won all 20 in both orientations, with mean duration rising
from 401 to 524 ticks. The Relay seat split is specific to its matchup with
Scout Pressure, and the Java probe also exposes the checkpoint’s dependence on
board orientation. [Java rotation probe](benchmarks/raisocketai-orientation-java-8x8.json)

Each result uses seeds 7, 11, 23, 42, 57, 71, 89, 101, 131, and 157 with both
player assignments. Repeat `--seed` for each seed to reproduce the logs.
The commands below use the default two seeds for a shorter check. Use a JDK
17 or newer for the TMA build.

```sh
.venv/bin/micro-rts-eval --policy raisocketai --engine java --opponent mayari \
  --reference .cache/microrts-reference --rai-source .cache/rai-source

git clone https://github.com/MazzaAlessandro/TMA.git .cache/tma-source
git -C .cache/tma-source checkout --detach 7eee64e20deceaa19a65d06b7935a7c1ec7cffa6
.venv/bin/micro-rts-eval --policy raisocketai --engine java --opponent tma \
  --reference .cache/microrts-reference --rai-source .cache/rai-source \
  --tma-source .cache/tma-source

.venv/bin/micro-rts-eval --policy raisocketai --engine native --opponent scout-pressure \
  --rai-source .cache/rai-source
```

Upstream sources and attribution are listed in [third-party notices](THIRD_PARTY_NOTICES.md).
