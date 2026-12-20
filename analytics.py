from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

from config import SMSConfig
from data_pipeline import HeatDataGenerator
from simulation_engine import run_simulation


class SMSAnalytics:
    """
    Analytics and KPI computation engine for SMS-II facility simulation event logs.
    Computes queue delays, thermal losses, equipment utilization, and bottleneck reports.
    """

    def __init__(self, config: SMSConfig, event_df: pd.DataFrame) -> None:
        self.config = config
        self.event_df = event_df.copy()
        if not self.event_df.empty and "processing_time" not in self.event_df.columns:
            self.event_df["processing_time"] = self.event_df["end_time"] - self.event_df["start_time"]

    def compute_queue_summary(self) -> pd.DataFrame:
        """
        Groups event logs by stage_name and calculates:
        mean_queue_delay, max_queue_delay, and total_queue_delay.
        """
        if self.event_df.empty:
            return pd.DataFrame(
                columns=["stage_name", "mean_queue_delay", "max_queue_delay", "total_queue_delay"]
            )

        summary = (
            self.event_df.groupby("stage_name")["queue_delay"]
            .agg(
                mean_queue_delay="mean",
                max_queue_delay="max",
                total_queue_delay="sum",
            )
            .reset_index()
        )
        return summary

    def compute_thermal_loss(self) -> pd.DataFrame:
        """
        Calculates inter-stage transfer waiting times (specifically delay spent in ladle
        between BOF completion and CCM start: LRF, VD, and CCM queue delays).
        Computes temperature drop: thermal_loss_deg_c = total_ladle_wait_time * config.k_thermal.
        Returns a DataFrame aggregated per heat_id.
        """
        if self.event_df.empty:
            return pd.DataFrame(
                columns=["heat_id", "total_ladle_wait_time", "thermal_loss_deg_c"]
            )

        # Ladle wait time occurs between BOF completion and CCM start (queue delays at LRF, VD, CCM)
        ladle_stages = ["lrf", "vd", "ccm"]
        ladle_events = self.event_df[self.event_df["stage_name"].isin(ladle_stages)]

        thermal_df = (
            ladle_events.groupby("heat_id")["queue_delay"]
            .sum()
            .reset_index()
            .rename(columns={"queue_delay": "total_ladle_wait_time"})
        )

        k_thermal = float(getattr(self.config, "k_thermal", 0.5))
        thermal_df["thermal_loss_deg_c"] = thermal_df["total_ladle_wait_time"] * k_thermal

        return thermal_df

    def compute_utilization(self, total_sim_time: Optional[float] = None) -> pd.DataFrame:
        """
        Computes Utilization Rate (U_m) per equipment stage:
            U_m = (Sum of Active Processing Time) / (Total Sim Time * N_m)
        where N_m is the resource capacity for stage m from SMSConfig.
        """
        if self.event_df.empty:
            return pd.DataFrame(
                columns=["stage_name", "active_processing_time", "capacity", "utilization"]
            )

        if total_sim_time is None or total_sim_time <= 0:
            total_sim_time = float(self.event_df["end_time"].max())

        capacity_map = {
            "bof": float(self.config.n_bof),
            "lrf": float(self.config.n_lrf),
            "vd": float(self.config.n_vd),
            "ccm": float(self.config.n_ccm),
        }

        util_df = (
            self.event_df.groupby("stage_name")["processing_time"]
            .sum()
            .reset_index()
            .rename(columns={"processing_time": "active_processing_time"})
        )

        util_df["capacity"] = util_df["stage_name"].map(capacity_map).fillna(1.0)
        util_df["utilization"] = util_df["active_processing_time"] / (
            total_sim_time * util_df["capacity"]
        )

        return util_df

    def get_bottleneck_report(self) -> Dict[str, Any]:
        """
        Returns a dictionary summarizing:
            - 'primary_bottleneck_stage': Stage with the highest average queue delay.
            - 'highest_utilized_unit': Stage with maximum U_m.
            - 'avg_thermal_loss_per_heat': Mean temperature loss across all heats.
        """
        queue_summary = self.compute_queue_summary()
        total_sim_time = float(self.event_df["end_time"].max()) if not self.event_df.empty else 1.0
        util_summary = self.compute_utilization(total_sim_time=total_sim_time)
        thermal_summary = self.compute_thermal_loss()

        primary_bottleneck = (
            queue_summary.sort_values("mean_queue_delay", ascending=False).iloc[0]["stage_name"]
            if not queue_summary.empty
            else "N/A"
        )

        highest_utilized = (
            util_summary.sort_values("utilization", ascending=False).iloc[0]["stage_name"]
            if not util_summary.empty
            else "N/A"
        )

        avg_thermal_loss = (
            float(thermal_summary["thermal_loss_deg_c"].mean())
            if not thermal_summary.empty
            else 0.0
        )

        return {
            "primary_bottleneck_stage": primary_bottleneck,
            "highest_utilized_unit": highest_utilized,
            "avg_thermal_loss_per_heat": avg_thermal_loss,
        }


if __name__ == "__main__":
    # 1. Setup configuration and generate test data
    config = SMSConfig()
    generator = HeatDataGenerator(config=config)
    heat_df = generator.generate_heats(num_heats=100, seed=42)

    # 2. Run simulation
    event_df = run_simulation(config=config, heat_data=heat_df)

    # 3. Instantiate analytics engine
    analytics = SMSAnalytics(config=config, event_df=event_df)

    # 4. Compute metrics
    queue_summary = analytics.compute_queue_summary()
    thermal_df = analytics.compute_thermal_loss()
    total_sim_time = float(event_df["end_time"].max())
    util_df = analytics.compute_utilization(total_sim_time=total_sim_time)
    report = analytics.get_bottleneck_report()

    # 5. Sanity checks and assertions
    print("=== QUEUE DELAY SUMMARY ===")
    print(queue_summary)

    print("\n=== THERMAL LOSS (First 5 Heats) ===")
    print(thermal_df.head())

    print("\n=== EQUIPMENT UTILIZATION ===")
    print(util_df)

    print("\n=== BOTTLENECK REPORT ===")
    print(report)

    # Assertions
    assert not queue_summary.empty, "Queue summary must not be empty"
    assert not thermal_df.empty, "Thermal loss dataframe must not be empty"
    assert (util_df["utilization"] >= 0.0).all() and (
        util_df["utilization"] <= 1.0
    ).all(), f"Utilization rates out of bounds [0.0, 1.0]:\n{util_df}"
    assert "primary_bottleneck_stage" in report
    assert "highest_utilized_unit" in report
    assert "avg_thermal_loss_per_heat" in report

    print("\nAnalytics sanity checks passed successfully!")
