from typing import List, Dict, Any
import simpy
import pandas as pd
import numpy as np

from config import SMSConfig
from data_pipeline import HeatDataGenerator


class SMSSimulation:
    """
    Simpy-based discrete-event simulation engine for SMS-II facility.
    Simulates heat flow through BOF -> LRF -> VD -> CCM resources.
    """

    def __init__(self, env: simpy.Environment, config: SMSConfig, heat_data: pd.DataFrame) -> None:
        self.env = env
        self.config = config
        self.heat_data = heat_data
        self.logs: List[Dict[str, Any]] = []

        # Resources
        n_bof = getattr(config, "n_bof", 2)
        n_lrf = getattr(config, "n_lrf", 2)
        n_vd = getattr(config, "n_vd", 1)
        n_ccm = getattr(config, "n_ccm", 2)

        self.resources = {
            "bof": simpy.Resource(env, capacity=n_bof),
            "lrf": simpy.Resource(env, capacity=n_lrf),
            "vd": simpy.Resource(env, capacity=n_vd),
            "ccm": simpy.Resource(env, capacity=n_ccm),
        }

    def process_heat(self, heat_row: pd.Series):
        """
        Simulates lifecycle of a single heat batch through BOF -> LRF -> VD -> CCM.
        """
        # Delay until planned tap time
        planned_tap = float(heat_row["planned_tap_time"])
        if planned_tap > self.env.now:
            yield self.env.timeout(planned_tap - self.env.now)

        heat_id = heat_row["heat_id"]
        stages = [
            ("bof", float(heat_row["bof_duration"])),
            ("lrf", float(heat_row["lrf_duration"])),
            ("vd", float(heat_row["vd_duration"])),
            ("ccm", float(heat_row["ccm_duration"])),
        ]

        for stage_name, duration in stages:
            resource = self.resources[stage_name]
            arrival_time = float(self.env.now)

            with resource.request() as req:
                yield req
                start_time = float(self.env.now)
                queue_delay = start_time - arrival_time

                yield self.env.timeout(duration)
                end_time = float(self.env.now)

                self.logs.append(
                    {
                        "heat_id": heat_id,
                        "stage_name": stage_name,
                        "unit_id": f"{stage_name.upper()}_UNIT",
                        "arrival_time": arrival_time,
                        "start_time": start_time,
                        "end_time": end_time,
                        "queue_delay": queue_delay,
                    }
                )


def run_simulation(config: SMSConfig, heat_data: pd.DataFrame) -> pd.DataFrame:
    """
    Sets up the SimPy environment, runs the simulation for all heats,
    and returns event logs as a Pandas DataFrame.
    """
    env = simpy.Environment()
    sim = SMSSimulation(env=env, config=config, heat_data=heat_data)

    for _, row in heat_data.iterrows():
        env.process(sim.process_heat(row))

    env.run()

    df_logs = pd.DataFrame(sim.logs)
    expected_columns = [
        "heat_id",
        "stage_name",
        "unit_id",
        "arrival_time",
        "start_time",
        "end_time",
        "queue_delay",
    ]
    if df_logs.empty:
        return pd.DataFrame(columns=expected_columns)
    return df_logs[expected_columns]


if __name__ == "__main__":
    config = SMSConfig()
    generator = HeatDataGenerator(config=config)
    heat_data = generator.generate_heats(num_heats=10, seed=42)

    df_results = run_simulation(config=config, heat_data=heat_data)

    # Sanity checks
    expected_columns = [
        "heat_id",
        "stage_name",
        "unit_id",
        "arrival_time",
        "start_time",
        "end_time",
        "queue_delay",
    ]
    assert list(df_results.columns) == expected_columns, f"Columns mismatch: {list(df_results.columns)}"

    # Assert that all 4 stages exist per heat
    stages_per_heat = df_results.groupby("heat_id")["stage_name"].nunique()
    assert (stages_per_heat == 4).all(), "Not all heats completed 4 stages!"
    assert len(df_results) == 40, f"Expected 40 log records for 10 heats x 4 stages, got {len(df_results)}"

    print("Simulation engine sanity check passed successfully!")
    print(df_results.head(8))
