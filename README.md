# footMARL

footMARL is a Multi-Agent Reinforcement Learning (MARL) framework for running attacking and defending Agents against each other on tracking frames. 

Inspired by this paper (https://arxiv.org/pdf/2606.06353) which creates a Reinforcement-Learning agent to maximise xFCS (a corner quality metric) but assumes a static defence, footMARL would allow the paper's authors to run adversarial experiments with two models. For example, in this paper they present an attacking agent which tries to increase xFCS, but do not model defensive changes which would minimise xFCS. 

footMARL allows you to define and train those two agents, then play them against each other with different configurations. With the right data, this could enable insights into equilibria states (i.e. those for which neither team can improve without the other team nullifying that improvement), or predicting how different approaches could be received by the opposition.

The agents shipped here use simulated annealing rather than a trained policy, because there is not enough data to train one. Any policy that implements `Agent.act` can replace them.

## Layout

```
footmarl/          the framework: everything that runs an experiment
  runner.py        Runner, AgentAction: the adversarial loop
  agents.py        Agent, StaticAgent, AnnealingAgent (DataBallPy simulated annealing)
  objective.py     objective_terms() and total(): defensive pressure and pitch control
  core.py          Side, Role, Pitch and the row helpers shared by the objective, agents and runner
app/               everything around it
  skillcorner.py   SkillCorner open-data loader for data/games/
  convert.py       the UI's JSON frame <-> a databallpy tracking row
  server.py        FastAPI app used by the web UI
  __main__.py      python -m app demo
data/games/        20 SkillCorner A-League matches (not saved in this repo)
web/               Vite + React viewer and experiment planner
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m app --rounds 2 --iterations 60
```

The data is missing from data/games, so you'll need to copy it in manually if running locally.

The demo loads Sydney FC's corner (match 1996435, frame 42677) and plays two rounds of an annealing attacker against an annealing defender:

```
step  0  start           objective +181.0440
step  1  attack (home)   objective +180.7702
step  2  defend (away)   objective +187.9064
step  3  attack (home)   objective +182.8680
step  4  defend (away)   objective +189.7275
```

`--agent static` plays two frozen teams instead. The run stops after three rounds with no change.

The UI runs the API on port 8000 and Vite on port 5173. Vite proxies `/api` to the API:

```bash
uvicorn app.server:app --reload
cd web && npm install && npm run dev
```

## The framework

A frame is one databallpy tracking row (a `pandas.Series`): `ball_x`, `ball_y`, `team_possession` (the attacking side, `"home"` or `"away"`) and `<side>_<shirt>_x`, `_y`, `_vx`, `_vy` for each player. Coordinates are metres from the pitch centre, and home attacks towards positive x, as in databallpy. The pitch is passed alongside as `(length, width)`.

```python
import pandas as pd
from footmarl import AnnealingAgent, Runner, StaticAgent
from footmarl.core import Role

start = pd.Series({
    "ball_x": 51.5, "ball_y": 33.5, "team_possession": "home",
    "home_9_x": 45.0, "home_9_y": 2.0, "home_9_vx": 0.0, "home_9_vy": 0.0,
    "away_1_x": 52.0, "away_1_y": 0.0, "away_1_vx": 0.0, "away_1_vy": 0.0,
})
runner = Runner(AnnealingAgent(Role.ATTACK, iterations=500), StaticAgent(), pitch=(105.0, 68.0))
actions = runner.run(start, max_rounds=8)
[action.objective for action in actions]   # one value per action
actions[-1].row                            # the final positions
```

Each round, the attacker moves its team, then the defender sees that row and moves its team. `run` returns a list of `AgentAction`s: the starting row, then one per move, so a full run has `1 + 2 * max_rounds` entries. Each records who moved (`mover` is `Role.ATTACK`, `Role.DEFEND` or `None` for the starting row), the row after the move, and its objective. The run stops early after three rounds in which neither move changes the objective by more than `1e-6`. Pass `objective=` to `Runner` to optimise something other than the default.

### The objective

`total(row, pitch)` is

    total = pressure + pitch_control

- **Pressure** is DataBallPy's `PressureObjective`: the mean pressure on the attackers, with a 9 m front distance.
- **Pitch control** is DataBallPy's `WeightedPitchControlObjective`, weighted by open-play xT. It is the xT-weighted share of the pitch the defence controls, so higher means the defence holds more of the dangerous space.

The attacker minimises the total and the defender maximises it. Both terms and their weights are defined once, by name, in `objective_terms(row, pitch)`. `total(row, pitch)` is their weighted sum, and `POST /score` returns each term's value and weight alongside it. `AgentObjective(start, pitch)` wraps them as a single DataBallPy objective term that measures the change from a starting row. `AnnealingAgent` hands that term to DataBallPy's `SimulatedAnnealing` with weight -1 for the attacker and +1 for the defender. So an agent optimises exactly what the runner scores.

### Adding an agent

Subclass `Agent`. `act` receives the current row, the side to move and the pitch, and returns a row. The runner copies back only that side's player columns, so an agent cannot move the opponents or the ball.

```python
from footmarl import Agent
from footmarl.core import Side, player_columns

class StepForward(Agent):
    def act(self, row, side, pitch):
        moved = row.copy()
        for column in player_columns(row, side):
            moved[column + "_x"] += 1 if side == Side.HOME else -1
        return moved
```

To make a new agent selectable in the UI, add its kind to `AgentConfig` in `app/server.py` and `SetupKind` in `web/src/plan.ts`.

## API

| Method | Path | Role |
| --- | --- | --- |
| GET | `/games` | matches in `data/games` |
| GET | `/games/{id}` | match summary, frame range and markers |
| GET | `/games/{id}/frames/{frame_id}` | one frame, with velocities and the attacking side |
| POST | `/score` | objective breakdown for a frame |
| POST | `/experiments` | run up to 24 attacker-v-defender matchups from one frame |

The API speaks JSON frames, which `app/convert.py` turns into rows with `<side>_<shirt>` columns, so player ids must be unique shirt numbers. `POST /experiments` body:

```json
{
  "frame": {
    "pitch_length": 105, "pitch_width": 68, "attacking": "home",
    "ball": { "x": 51.5, "y": 33.5, "z": 0 },
    "home": [{ "id": "9", "x": 45, "y": 2, "vx": 0, "vy": 0 }],
    "away": [{ "id": "1", "x": 52, "y": 0, "vx": 0, "vy": 0 }]
  },
  "experiments": [
    {
      "attack": { "kind": "anneal", "iterations": 1000, "step_size_m": 0.5, "patience": 1000 },
      "defence": { "kind": "static" },
      "rounds": 8
    }
  ]
}
```

Each result has `objective` (one value per turn), `final_objective`, `stopped_early`, and `steps`. Each step is `{ index, actor, role, objective, frame }`, where `actor` is the side that moved (`null` for the starting frame).
