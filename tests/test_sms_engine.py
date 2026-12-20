import pytest
import numpy as np
import pandas as pd

from config import SMSConfig, StageConfig
from data_pipeline import HeatDataGenerator
from simulation_engine import run_simulation
from analytics import SMSAnalytics
from optimizer import SMSOptimizer


@pytest.fixture
def default_config() -> SMSConfig:
    return SMSConfig(
        min_process_time=5.0,
        k_thermal=0.5,
        n_bof=2,
        n_lrf=2,
        n_vd=1,
        n_ccm=2,
        bof=StageConfig(mean_duration=40.0, std_duration=5.0),
        lrf=StageConfig(mean_duration=45.0, std_duration=6.0),
        vd=StageConfig(mean_duration=35.0, std_duration=4.0),
        ccm=StageConfig(mean_duration=50.0, std_duration=7.0),
    )


@pytest.fixture
def sample_heat_data(default_config: SMSConfig) -> pd.DataFrame:
    generator = HeatDataGenerator(config=default_config)
    return generator.generate_heats(num_heats=25, seed=42)


class TestDataPipeline:
    """Test suite for stochastic synthetic heat batch generator."""

    def test_generator_shape_and_columns(self, default_config: SMSConfig, sample_heat_data: pd.DataFrame):
        expected_columns = [
            "heat_id",
            "planned_tap_time",
            "bof_duration",
            "lrf_duration",
            "vd_duration",
            "ccm_duration",
        ]
        assert list(sample_heat_data.columns) == expected_columns
        assert len(sample_heat_data) == 25

    def test_duration_bounds_and_positivity(self, default_config: SMSConfig, sample_heat_data: pd.DataFrame):
        duration_cols = ["bof_duration", "lrf_duration", "vd_duration", "ccm_duration"]
        min_allowed = max(5.0, default_config.min_process_time)
        for col in duration_cols:
            assert (sample_heat_data[col] >= min_allowed).all()
            assert not sample_heat_data[col].isna().any()


class TestSimulationEngine:
    """Test suite for discrete-event SimPy simulation execution."""

    def test_simulation_log_integrity(self, default_config: SMSConfig, sample_heat_data: pd.DataFrame):
        event_df = run_simulation(config=default_config, heat_data=sample_heat_data)

        assert not event_df.empty
        expected_cols = [
            "heat_id",
            "stage_name",
            "unit_id",
            "arrival_time",
            "start_time",
            "end_time",
            "queue_delay",
        ]
        assert list(event_df.columns) == expected_cols

        # All 25 heats must complete 4 stages = 100 events
        assert len(event_df) == 25 * 4

        # Temporal physical validity: arrival <= start <= end
        assert (event_df["start_time"] >= event_df["arrival_time"]).all()
        assert (event_df["end_time"] >= event_df["start_time"]).all()

        # Non-negative queue delays
        assert (event_df["queue_delay"] >= 0.0).all()
        assert np.isclose(event_df["queue_delay"], event_df["start_time"] - event_df["arrival_time"]).all()


class TestAnalyticsEngine:
    """Test suite for KPI metrics, queue analysis, and utilization bounds."""

    def test_utilization_bounds_and_report(self, default_config: SMSConfig, sample_heat_data: pd.DataFrame):
        event_df = run_simulation(config=default_config, heat_data=sample_heat_data)
        analytics = SMSAnalytics(config=default_config, event_df=event_df)

        total_sim_time = float(event_df["end_time"].max())
        util_df = analytics.compute_utilization(total_sim_time=total_sim_time)
        queue_df = analytics.compute_queue_summary()
        thermal_df = analytics.compute_thermal_loss()
        report = analytics.get_bottleneck_report()

        # Utilization in [0.0, 1.0]
        assert (util_df["utilization"] >= 0.0).all()
        assert (util_df["utilization"] <= 1.0).all()

        # Check queue summary
        assert set(queue_df["stage_name"]) == {"bof", "lrf", "vd", "ccm"}

        # Thermal loss non-negative
        assert (thermal_df["thermal_loss_deg_c"] >= 0.0).all()

        # Bottleneck report keys
        assert "primary_bottleneck_stage" in report
        assert "highest_utilized_unit" in report
        assert "avg_thermal_loss_per_heat" in report


class TestOptimizerEngine:
    """Test suite for Mixed-Integer Linear Programming scheduler."""

    def test_optimizer_monotonicity_and_efficacy(self, default_config: SMSConfig, sample_heat_data: pd.DataFrame):
        # 1. Baseline Run
        base_events = run_simulation(config=default_config, heat_data=sample_heat_data)
        base_avg_delay = float(base_events["queue_delay"].mean())

        # 2. Optimization
        optimizer = SMSOptimizer(config=default_config, heat_data=sample_heat_data)
        optimized_df = optimizer.build_and_solve()

        # Check output structure
        assert "optimized_tap_time" in optimized_df.columns
        assert len(optimized_df) == len(sample_heat_data)

        # Monotonicity check
        tap_times = optimized_df["optimized_tap_time"].to_numpy()
        tap_diffs = np.diff(tap_times)
        assert (tap_diffs > 0).all(), "Optimized tap times must be strictly increasing"

        # 3. Optimized Simulation Run
        opt_input = optimized_df.copy()
        opt_input["planned_tap_time"] = opt_input["optimized_tap_time"]
        opt_input = opt_input.sort_values("planned_tap_time").reset_index(drop=True)

        opt_events = run_simulation(config=default_config, heat_data=opt_input)
        opt_avg_delay = float(opt_events["queue_delay"].mean())

        # Efficacy check: Optimized delay strictly lower or equal to baseline delay
        assert opt_avg_delay <= base_avg_delay, (
            f"Optimization regression! Opt delay: {opt_avg_delay:.2f}, Base delay: {base_avg_delay:.2f}"
        )
