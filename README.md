# footMARL

Two agents take turns on one tracking frame. The home agent may change the home team, the away agent may change the away team, and the updated frame is handed to the other agent until the iteration limit. Every frame is kept so a Campos view can play the sequence back.

The backend is one file, `footmarl.py`. The Campos UI is not built yet. The plan is below.

## Run the demo

`footmarl.py` needs FastAPI. From a virtualenv that has it:

```bash
python footmarl.py
```

Two iterations of the built-in placeholders print five frames. `nudge_home` steps every home player +1 m in x. `nudge_away` steps every away player −1 m in x. The ball stays where it started.

```
step 0 actor=None  home [h1=-10, h2=-8]  away [a1=10, a2=8]  ball=0
step 1 actor=home  home [h1=-9, h2=-7]  away [a1=10, a2=8]  ball=0
step 2 actor=away  home [h1=-9, h2=-7]  away [a1=9, a2=7]  ball=0
step 3 actor=home  home [h1=-8, h2=-6]  away [a1=9, a2=7]  ball=0
step 4 actor=away  home [h1=-8, h2=-6]  away [a1=8, a2=6]  ball=0
```

Serve the same app:

```bash
uvicorn footmarl:app --reload
```

## How a turn works

`run(home_agent, away_agent, frame, iterations)` copies the input frame as step 0 (`actor` is null). Each iteration is one home move followed by one away move. The away agent sees the frame after the home move. `iterations` is how many times that pair repeats, so the stored list has `1 + 2 * iterations` frames.

An agent implements `act(self, frame, side)` and returns the players for `side`. `apply_team` copies a returned player back only when that id already belongs to that side. Omitted players stay put. Unknown ids are dropped. The other team and the ball are copied through unchanged.

Coordinates are metres with the origin at the pitch centre, the same frame databallpy uses. Default pitch is 105 × 68 m.

## Adding an agent

Subclass `Agent`, implement `act`, and call `register`. The name is what `POST /run` selects. `PlaceholderAgent` is the stand-in: it shifts every player on its team by a fixed `(dx, dy)`.

```python
class HoldAgent(Agent):
    name = "hold"

    def act(self, frame, side):
        return list(frame.team(side))

register(HoldAgent())
```

Registered names today: `nudge_home`, `nudge_away`.

## API

Runs are kept in memory on the process. Restarting the server drops them.

| Method | Path | Role |
| --- | --- | --- |
| GET | `/agents` | registered agent names |
| POST | `/run` | play two agents for `iterations` turns |
| GET | `/runs/{id}` | every stored frame, in order |

`POST /run` body:

```json
{
  "home_agent": "nudge_home",
  "away_agent": "nudge_away",
  "iterations": 2,
  "frame": {
    "pitch_length": 105,
    "pitch_width": 68,
    "ball": { "x": 0, "y": 0, "z": 0.2 },
    "home": [{ "id": "h1", "x": -10, "y": 0, "vx": 0, "vy": 0 }],
    "away": [{ "id": "a1", "x": 10, "y": 0, "vx": 0, "vy": 0 }]
  }
}
```

`iterations` must be from 1 to 200. The response is `{ "id", "steps" }`. `GET /runs/{id}` returns `{ "id", "steps": [{ "index", "actor", "frame" }] }`. `actor` is `null` on the input frame, then `"home"` or `"away"` for the agent that just moved. Each `frame` is the full snapshot (home, away, ball, pitch). A step is small enough that the whole frame is stored, which is what the player needs to draw.

## Campos UI plan

The pitch should follow the viewer in `/Users/amar/Documents/football_viz`: Vite, React, TypeScript, and `@withqwerty/campos-stadia`. Marks are drawn on a sibling SVG with the same viewBox as `Pitch`. `Pitch` children have to be native SVG elements, so player and ball marks stay on that overlay, as in `web/src/TrackingMarks.tsx` there.

1. **Scaffold `web/`.** Vite on 5173, FastAPI on 8000, proxy `/api` to the backend and strip the prefix. Health is a successful `GET /agents`.

2. **Convert one stored frame into Campos marks.** The runner keeps metres, centre origin, home attacking increasing x. The pitch uses `attackingDirection = "right"`. Map a player with the same formula as `football_viz/server/snapshot.py`: `x = (x_m + length / 2) / length * 100`, `y = (y_m + width / 2) / width * 100`, clamped to 0–100. Home and away become one player list with `side` set. Ball z is kept for a later label and is not used to place the mark. Shirt number can be the id until a roster exists.

3. **Draw the current step.** Reuse the overlay pattern: home and away colours, a ball mark, optional velocity ticks from `vx` and `vy` when they are non-zero. The first screen shows step 0 of a run. No defender checkboxes and no annealing controls.

4. **Wire the controls.** Two selects filled from `GET /agents`, a numeric iteration field, and a Run button. Run sends `POST /run` with the starting frame, then `GET /runs/{id}`, and stores the step list in React state.

5. **Play the sequence.** Play / pause and a scrubber over `steps`. The label names the actor of the visible step (`start`, `home`, or `away`) and the step index. Playback walks the stored frames in order. Changing either agent or the iteration count leaves the last sequence on screen until Run is pressed again.

6. **Choose the starting frame.** The first UI uses the demo frame already in `demo_frame()` so the pitch can be checked before any match catalog exists. The next step accepts an arbitrary frame: paste the `POST /run` frame JSON, or load one tracking row (home, away, ball) once a game catalog is connected. The runner already accepts that shape, so the UI only has to supply it.

7. **Leave agent choice as a name.** A new policy shows up in both dropdowns after `register`, with no frontend change. The UI never sends positions back as an agent move. Movement comes from `act`.
