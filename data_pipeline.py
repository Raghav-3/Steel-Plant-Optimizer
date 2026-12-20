from typing import Optional
import numpy as np
import pandas as pd

from config import SMSConfig


class HeatDataGenerator:
    """
    Generates stochastic synthetic operational data for heat batches moving through
    BOF -> LRF -> VD -> CCM stages in an SMS facility.
    """

    def __init__(self, config: SMSConfig) -> None:
        self.config = config

    def generate_heats(self, num_heats: int = 100, seed: int = 42) -> pd.DataFrame:
        """
        Generates Gaussian-distributed process times clipped at min_process_time,
        along with nominal planned tap times spaced 30 minutes apart.

        Parameters
        ----------
        num_heats : int
            Number of heat batches to generate. Default is 100.
        seed : int
            Random seed for reproducibility. Default is 42.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            ['heat_id', 'planned_tap_time', 'bof_duration', 'lrf_duration', 'vd_duration', 'ccm_duration']
        """
        rng = np.random.default_rng(seed)

        # Min process time (minimum 5.0 mins)
        a_min = max(5.0, float(self.config.min_process_time))

        heat_ids = [f"H{i+1:04d}" for i in range(num_heats)]
        planned_tap_times = [float(i * 30.0) for i in range(num_heats)]

        # Generate Gaussian-distributed process times clipped at a_min
        bof_durations = np.clip(
            rng.normal(loc=self.config.bof.mean_duration, scale=self.config.bof.std_duration, size=num_heats),
            a_min=a_min,
            a_max=None,
        )
        lrf_durations = np.clip(
            rng.normal(loc=self.config.lrf.mean_duration, scale=self.config.lrf.std_duration, size=num_heats),
            a_min=a_min,
            a_max=None,
        )
        vd_durations = np.clip(
            rng.normal(loc=self.config.vd.mean_duration, scale=self.config.vd.std_duration, size=num_heats),
            a_min=a_min,
            a_max=None,
        )
        ccm_durations = np.clip(
            rng.normal(loc=self.config.ccm.mean_duration, scale=self.config.ccm.std_duration, size=num_heats),
            a_min=a_min,
            a_max=None,
        )

        df = pd.DataFrame(
            {
                "heat_id": heat_ids,
                "planned_tap_time": planned_tap_times,
                "bof_duration": bof_durations,
                "lrf_duration": lrf_durations,
                "vd_duration": vd_durations,
                "ccm_duration": ccm_durations,
            }
        )

        return df


if __name__ == "__main__":
    config = SMSConfig()
    generator = HeatDataGenerator(config=config)
    df = generator.generate_heats(num_heats=100, seed=42)

    # Sanity checks and assertions
    expected_columns = [
        "heat_id",
        "planned_tap_time",
        "bof_duration",
        "lrf_duration",
        "vd_duration",
        "ccm_duration",
    ]
    assert list(df.columns) == expected_columns, f"Expected columns {expected_columns}, got {list(df.columns)}"
    assert df.shape == (100, 6), f"Expected shape (100, 6), got {df.shape}"

    # Verify non-negative / >= min_process_time durations
    duration_cols = ["bof_duration", "lrf_duration", "vd_duration", "ccm_duration"]
    min_allowed = max(5.0, float(config.min_process_time))
    for col in duration_cols:
        assert (df[col] >= min_allowed).all(), f"Found duration in {col} less than {min_allowed} mins"

    print("Sanity check passed successfully!")
    print(df.head())
