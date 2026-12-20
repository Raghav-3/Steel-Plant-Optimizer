# test_pipeline.py
"""Unified Master Test Suite for SMS-II Simulation Engine."""

import sys
import pandas as pd
import numpy as np

def run_system_verification():
    print("=" * 60)
    print("      SMS-II SYSTEM INTEGRATION & VERIFICATION TEST      ")
    print("=" * 60)

    # 1. Test config.py
    print("\n[1/5] Testing config.py loading...")
    try:
        from config import SMSConfig
        config = SMSConfig()
        print(f"  ✓ Config instantiated. BOF: {config.n_bof}, LRF: {config.n_lrf}, VD: {config.n_vd}, CCM: {config.n_ccm}")
    except Exception as e:
        print(f"  ✕ FAILED to load config.py: {e}")
        sys.exit(1)

    # 2. Test data_pipeline.py
    print("\n[2/5] Testing data_pipeline.py (Data Generation)...")
    try:
        from data_pipeline import HeatDataGenerator
        generator = HeatDataGenerator(config)
        heat_df = generator.generate_heats(num_heats=20, seed=42)
        
        # Data integrity checks
        assert len(heat_df) == 20, "Heat count mismatch!"
        required_cols = ['heat_id', 'planned_tap_time', 'bof_duration', 'lrf_duration', 'vd_duration', 'ccm_duration']
        assert all(col in heat_df.columns for col in required_cols), "Missing columns in generated dataset!"
        assert (heat_df[['bof_duration', 'lrf_duration', 'vd_duration', 'ccm_duration']] > 0).all().all(), "Negative process durations detected!"
        print(f"  ✓ Generated 20 heats successfully. Sample shape: {heat_df.shape}")
    except Exception as e:
        print(f"  ✕ FAILED data_pipeline.py test: {e}")
        sys.exit(1)

    # 3. Test simulation_engine.py
    print("\n[3/5] Testing simulation_engine.py (SimPy Core)...")
    try:
        from simulation_engine import run_simulation
        event_df = run_simulation(config, heat_df)
        
        # Log integrity checks
        assert len(event_df) > 0, "Event log is empty!"
        event_cols = ['heat_id', 'stage_name', 'unit_id', 'arrival_time', 'start_time', 'end_time', 'queue_delay']
        assert all(col in event_df.columns for col in event_cols), "Missing columns in event logs!"
        assert (event_df['queue_delay'] >= 0).all(), "Negative queue delay detected!"
        assert (event_df['end_time'] >= event_df['start_time']).all(), "End time occurs before start time!"
        print(f"  ✓ SimPy execution completed. Logged {len(event_df)} events across 20 heats.")
    except Exception as e:
        print(f"  ✕ FAILED simulation_engine.py test: {e}")
        sys.exit(1)

    # 4. Test analytics.py
    print("\n[4/5] Testing analytics.py (KPI & Bottleneck Engine)...")
    try:
        from analytics import SMSAnalytics
        analytics = SMSAnalytics(config, event_df)
        
        queue_summary = analytics.compute_queue_summary()
        thermal_df = analytics.compute_thermal_loss()
        total_sim_time = event_df['end_time'].max()
        util_df = analytics.compute_utilization(total_sim_time)
        report = analytics.get_bottleneck_report()
        
        # Metric bounds checks
        assert not queue_summary.empty, "Queue summary returned empty DataFrame!"
        assert not thermal_df.empty, "Thermal loss returned empty DataFrame!"
        assert (util_df['utilization'] >= 0.0).all() and (util_df['utilization'] <= 1.0).all(), "Utilization out of range [0, 1]!"
        print(f"  ✓ Analytics calculations verified. Primary Bottleneck: {report.get('primary_bottleneck_stage', 'N/A')}")
    except Exception as e:
        print(f"  ✕ FAILED analytics.py test: {e}")
        sys.exit(1)

    # 5. Test optimizer.py
    print("\n[5/5] Testing optimizer.py (PuLP MILP Scheduler)...")
    try:
        from optimizer import SMSOptimizer
        optimizer = SMSOptimizer(config, heat_df)
        optimized_df = optimizer.build_and_solve()
        
        # Schedule optimization sanity checks
        assert 'optimized_tap_time' in optimized_df.columns, "Optimizer failed to add 'optimized_tap_time' column!"
        # Check monotonicity (t_{j+1} > t_j)
        tap_times = optimized_df['optimized_tap_time'].values
        assert (np.diff(tap_times) > 0).all(), "Optimized tapping times are not strictly increasing!"
        print("  ✓ MILP Optimizer solved successfully. Schedule monotonicity confirmed.")
    except Exception as e:
        print(f"  ✕ FAILED optimizer.py test: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  ALL 5 MODULES PASSED VERIFICATION WITH 100% SUCCESS  ")
    print("=" * 60)
    print("You can now safely run: streamlit run app.py")

if __name__ == "__main__":
    run_system_verification()