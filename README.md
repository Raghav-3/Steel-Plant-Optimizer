# Steel Melt Shop Scheduling Simulator

How much can a steel shop reduce ladle waiting by changing when it starts each batch? When would adding equipment make a bigger difference?

This project compares a fixed 30-minute release schedule with a schedule calculated by linear programming. A SimPy simulation tracks each batch of steel (a *heat*) through four processing stages. The Streamlit dashboard lets you change equipment counts and processing times, inspect queues and export a schedule.

**The model uses synthetic data.** The SMS-II layout is inspired by SAIL Rourkela. All results below come from simulation and have not been validated against plant records.

## Example results

The experiment uses 100 heats, random seed 42 and the default processing times. Each schedule uses the same sampled durations. Only the number of vacuum degassers (VDs) changes between equipment scenarios.

| VDs | Schedule | Mean ladle wait per heat (min) | Mean estimated temperature drop (°C) | Time to finish 100 heats (min) |
|---:|---|---:|---:|---:|
| 1 | Fixed | 233.18 | 116.59 | 3,604.39 |
| 1 | Paced | 7.92 | 3.96 | 3,774.36 |
| 2 | Fixed | 1.68 | 0.84 | 3,130.87 |
| 2 | Paced | 0.80 | 0.40 | 3,128.90 |

**With one VD**, pacing reduced average ladle waiting by 96.6%, but the last heat finished about 170 minutes later. Delaying releases kept steel out of queues at the cost of a longer production run.

**With two VDs**, both schedules finished within two minutes of each other. In this run, adding capacity had a much larger effect on completion time than adjusting releases. An investment decision would also require equipment costs and results across multiple seeds.

## Run locally

Use Python 3.12. From the project root, create a virtual environment.

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run:

```bash
python -m pip install -r requirements.txt "pulp==3.3.2"
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The version pin keeps the CBC solver interface used in [optimizer.py](optimizer.py) available.

### Try a capacity upgrade

1. Leave the batch size at **100** and the seed at **42**. Select **Execute Simulation & Optimization**.
2. Compare the fixed and paced schedules. Inspect the Gantt chart for gaps between operations.
3. Under **CapEx Upgrade Scenario Comparison**, enable **Simulate +1 CapEx Unit Upgrade**, choose **Vacuum Degasser (+1 VD)** and run again.
4. Repeat with a different seed to check whether the result holds. Download the scheduled heat times as `sail_sms2_optimized_schedule.csv`.

The upgrade selector also supports adding one BOF converter or one continuous caster.

## How the model works

Every heat follows the same route. Equipment units within a stage operate in parallel.

| Stage | Function | Units | Mean duration (min) | Standard deviation (min) |
|---|---|---:|---:|---:|
| BOF · Basic oxygen furnace | Convert hot metal into steel | 2 | 40 | 5 |
| LRF · Ladle refining furnace | Adjust chemistry and temperature | 2 | 45 | 6 |
| VD · Vacuum degasser | Remove dissolved gases | 1 | 35 | 4 |
| CCM · Continuous casting machine | Cast liquid steel into solid sections | 2 | 50 | 7 |

### Release scheduling

[The generator](data_pipeline.py) samples processing times and assigns baseline releases at 0, 30, 60 minutes and so on. The simulator treats each release as the time a heat can enter the BOF queue.

[The scheduler](optimizer.py) uses PuLP and CBC to choose continuous release times. It fixes the first release at zero and minimises the sum of release times while preserving heat order. Two rules constrain consecutive releases.

- **Shop capacity.** Divide each stage's mean processing time by its unit count. The largest ratio sets the minimum release gap, subject to a five-minute floor. At the defaults, the ratios are 20, 22.5, 35 and 25 minutes. The single VD therefore sets a 35-minute minimum.
- **Caster spacing.** Project arrival at the caster by adding the sampled BOF, LRF and VD durations to each release time. Consecutive projected arrivals must be separated by at least the preceding heat's casting duration divided by the caster count.

If CBC returns a non-optimal status, the code falls back to evenly spaced releases using the shop capacity gap. That fallback does not enforce the extra caster spacing rule.

### Measuring the outcome

[The simulator](simulation_engine.py) records actual waits as heats compete for equipment. [The analytics module](analytics.py) calculates stage delays, utilisation and estimated temperature loss.

- **Ladle wait** sums the queues before LRF, VD and CCM for each heat. It excludes the initial BOF queue.
- **Temperature drop** equals ladle wait multiplied by the configured cooling rate. At the default 0.5 °C/min, a 12-minute wait gives an estimated 6 °C drop. This metric changes in direct proportion to waiting time.
- **Batch completion time** is the last recorded end time, measured from the first release at minute zero.

The scheduler uses sampled durations in advance and estimates caster arrivals without queue delays. It does not directly minimise waiting or completion time. The simulation measures both after scheduling.

## Reproduce the table

Run this Python snippet from the project root. Each row prints the VD count, schedule, mean ladle wait, mean temperature drop and batch completion time.

```python
from config import SMSConfig
from data_pipeline import HeatDataGenerator
from optimizer import SMSOptimizer
from simulation_engine import run_simulation
from analytics import SMSAnalytics
for units in (1,2):
    cfg = SMSConfig(n_vd=units)
    heats = HeatDataGenerator(cfg).generate_heats(num_heats=100, seed=42)
    plan = SMSOptimizer(cfg, heats).build_and_solve()
    paced = plan.assign(planned_tap_time=plan.optimized_tap_time)
    for label, batch in [('Fixed', heats), ('Paced', paced)]:
        events = run_simulation(cfg, batch)
        loss = SMSAnalytics(cfg, events).compute_thermal_loss()
        print(units, label, round(loss.total_ladle_wait_time.mean(), 2),
              round(loss.thermal_loss_deg_c.mean(), 2), round(events.end_time.max(), 2))
```

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

The test suite lives in [tests/](tests/). The experiment above exercises the scheduling and simulation modules independently of the dashboard.
