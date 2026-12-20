from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import SMSConfig, StageConfig
from data_pipeline import HeatDataGenerator
from simulation_engine import run_simulation
from analytics import SMSAnalytics
from optimizer import SMSOptimizer


# -----------------------------------------------------------------------------
# 1. Page Configuration & Custom Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="SAIL SMS-II Process Bottleneck & Scheduling Engine",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Industrial CSS Styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.0rem;
        color: #4B5563;
        margin-bottom: 1.2rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.7rem;
        font-weight: 700;
    }
    .scenario-card {
        padding: 1rem;
        background-color: #F8FAFC;
        border-left: 4px solid #3B82F6;
        border-radius: 4px;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">🏭 SAIL SMS-II Process Bottleneck & Scheduling Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Discrete-Event Simulation (SimPy) & Mixed-Integer Linear Programming (PuLP) Platform | SAIL Rourkela</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. Cached Execution Pipeline
# -----------------------------------------------------------------------------
@st.cache_data
def run_full_pipeline(
    n_bof: int,
    n_lrf: int,
    n_vd: int,
    n_ccm: int,
    bof_mean: float,
    bof_std: float,
    lrf_mean: float,
    lrf_std: float,
    vd_mean: float,
    vd_std: float,
    ccm_mean: float,
    ccm_std: float,
    k_thermal: float,
    num_heats: int = 100,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """
    Executes data generation, baseline simulation, analytics, MILP optimization,
    and optimized simulation with end-to-end caching.
    """
    # 1. Configuration
    config = SMSConfig(
        n_bof=n_bof,
        n_lrf=n_lrf,
        n_vd=n_vd,
        n_ccm=n_ccm,
        k_thermal=k_thermal,
        bof=StageConfig(mean_duration=bof_mean, std_duration=bof_std),
        lrf=StageConfig(mean_duration=lrf_mean, std_duration=lrf_std),
        vd=StageConfig(mean_duration=vd_mean, std_duration=vd_std),
        ccm=StageConfig(mean_duration=ccm_mean, std_duration=ccm_std),
    )

    # 2. Synthetic Data Pipeline (Baseline)
    generator = HeatDataGenerator(config=config)
    baseline_df = generator.generate_heats(num_heats=num_heats, seed=seed)

    # 3. Baseline Simulation & Analytics
    baseline_events = run_simulation(config=config, heat_data=baseline_df)
    baseline_analytics = SMSAnalytics(config=config, event_df=baseline_events)
    baseline_report = baseline_analytics.get_bottleneck_report()

    # 4. MILP Optimization
    optimizer = SMSOptimizer(config=config, heat_data=baseline_df)
    optimized_df = optimizer.build_and_solve()

    # 5. Prepare Optimized Input for Simulation
    opt_sim_input = optimized_df.copy()
    opt_sim_input["planned_tap_time"] = opt_sim_input["optimized_tap_time"]
    opt_sim_input = opt_sim_input.sort_values("planned_tap_time").reset_index(drop=True)

    # 6. Optimized Simulation & Analytics
    opt_events = run_simulation(config=config, heat_data=opt_sim_input)
    opt_analytics = SMSAnalytics(config=config, event_df=opt_events)
    opt_report = opt_analytics.get_bottleneck_report()

    # 7. Utilization summaries
    baseline_util = baseline_analytics.compute_utilization()
    opt_util = opt_analytics.compute_utilization()

    util_merged = pd.merge(
        baseline_util[["stage_name", "utilization"]].rename(columns={"utilization": "baseline_utilization"}),
        opt_util[["stage_name", "utilization"]].rename(columns={"utilization": "optimized_utilization"}),
        on="stage_name",
    )

    return (
        baseline_df,
        baseline_events,
        optimized_df,
        opt_events,
        baseline_report,
        opt_report,
        util_merged,
    )


# -----------------------------------------------------------------------------
# 3. Sidebar Controls
# -----------------------------------------------------------------------------
st.sidebar.header("⚙️ Plant Configuration & Sizing")

with st.sidebar.expander("🏗️ Equipment Units (Capacities)", expanded=True):
    n_bof = st.slider("BOF Converters (N_BOF)", min_value=1, max_value=4, value=2, step=1)
    n_lrf = st.slider("Ladle Refining Furnaces (N_LRF)", min_value=1, max_value=4, value=2, step=1)
    n_vd = st.slider("Vacuum Degassers (N_VD)", min_value=1, max_value=3, value=1, step=1)
    n_ccm = st.slider("Continuous Casters (N_CCM)", min_value=1, max_value=4, value=2, step=1)

with st.sidebar.expander("⏱️ Stage Processing Times (mins)", expanded=False):
    st.markdown("**BOF Duration**")
    bof_mean = st.slider("BOF Mean", 20.0, 70.0, 40.0, 1.0)
    bof_std = st.slider("BOF Std Dev", 1.0, 15.0, 5.0, 0.5)

    st.markdown("**LRF Duration**")
    lrf_mean = st.slider("LRF Mean", 20.0, 80.0, 45.0, 1.0)
    lrf_std = st.slider("LRF Std Dev", 1.0, 15.0, 6.0, 0.5)

    st.markdown("**VD Duration**")
    vd_mean = st.slider("VD Mean", 15.0, 60.0, 35.0, 1.0)
    vd_std = st.slider("VD Std Dev", 1.0, 12.0, 4.0, 0.5)

    st.markdown("**CCM Duration**")
    ccm_mean = st.slider("CCM Mean", 30.0, 90.0, 50.0, 1.0)
    ccm_std = st.slider("CCM Std Dev", 1.0, 15.0, 7.0, 0.5)

with st.sidebar.expander("🌡️ Metallurgical Parameters", expanded=False):
    k_thermal = st.number_input(
        "Thermal Loss Factor (k_thermal in °C/min)",
        min_value=0.1,
        max_value=2.5,
        value=0.5,
        step=0.05,
    )
    num_heats = st.slider("Batch Size (Heats)", min_value=20, max_value=150, value=100, step=10)
    sim_seed = st.number_input("Simulation Seed", min_value=1, max_value=9999, value=42, step=1)

with st.sidebar.expander("🔬 CapEx Upgrade Scenario Comparison", expanded=False):
    enable_capex_scenario = st.checkbox("Simulate +1 CapEx Unit Upgrade", value=False)
    capex_upgrade_unit = st.selectbox(
        "Select Upgrade Unit:",
        ["Vacuum Degasser (+1 VD)", "Continuous Caster (+1 CCM)", "BOF Converter (+1 BOF)"],
        index=0,
    )

run_button = st.sidebar.button("🚀 Execute Simulation & Optimization", type="primary", width="stretch")


# -----------------------------------------------------------------------------
# 4. Pipeline Execution (Current vs. CapEx)
# -----------------------------------------------------------------------------
(
    baseline_df,
    baseline_events,
    optimized_df,
    opt_events,
    baseline_report,
    opt_report,
    util_comparison_df,
) = run_full_pipeline(
    n_bof=n_bof,
    n_lrf=n_lrf,
    n_vd=n_vd,
    n_ccm=n_ccm,
    bof_mean=bof_mean,
    bof_std=bof_std,
    lrf_mean=lrf_mean,
    lrf_std=lrf_std,
    vd_mean=vd_mean,
    vd_std=vd_std,
    ccm_mean=ccm_mean,
    ccm_std=ccm_std,
    k_thermal=k_thermal,
    num_heats=num_heats,
    seed=sim_seed,
)

# Optional CapEx scenario execution
capex_opt_report = None
capex_events = None
if enable_capex_scenario and capex_upgrade_unit is not None:
    unit_str = str(capex_upgrade_unit)
    n_bof_capex = n_bof + (1 if "BOF" in unit_str else 0)
    n_vd_capex = n_vd + (1 if "VD" in unit_str else 0)
    n_ccm_capex = n_ccm + (1 if "CCM" in unit_str else 0)

    (
        _,
        _,
        _,
        capex_events,
        _,
        capex_opt_report,
        _,
    ) = run_full_pipeline(
        n_bof=n_bof_capex,
        n_lrf=n_lrf,
        n_vd=n_vd_capex,
        n_ccm=n_ccm_capex,
        bof_mean=bof_mean,
        bof_std=bof_std,
        lrf_mean=lrf_mean,
        lrf_std=lrf_std,
        vd_mean=vd_mean,
        vd_std=vd_std,
        ccm_mean=ccm_mean,
        ccm_std=ccm_std,
        k_thermal=k_thermal,
        num_heats=num_heats,
        seed=sim_seed,
    )


# -----------------------------------------------------------------------------
# 5. Main Dashboard Tabs
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Executive KPI Metrics",
        "📅 Interactive Gantt Chart",
        "🔍 Utilization & Bottleneck Analysis",
        "⚡ Schedule Optimization Comparison",
    ]
)

STAGE_COLORS = {
    "bof": "#EF4444",  # Red
    "lrf": "#F59E0B",  # Amber
    "vd": "#3B82F6",   # Blue
    "ccm": "#10B981",  # Green
}


# =============================================================================
# TAB 1: Executive KPI Metrics
# =============================================================================
with tab1:
    st.subheader("Key Performance Indicators (Baseline vs. MILP Optimized)")

    base_avg_delay = float(baseline_events["queue_delay"].mean())
    opt_avg_delay = float(opt_events["queue_delay"].mean())
    delay_delta = opt_avg_delay - base_avg_delay

    base_thermal = float(baseline_report.get("avg_thermal_loss_per_heat", 0.0))
    opt_thermal = float(opt_report.get("avg_thermal_loss_per_heat", 0.0))
    thermal_delta = opt_thermal - base_thermal

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Avg Queue Delay / Heat",
            value=f"{opt_avg_delay:.1f} mins",
            delta=f"{delay_delta:.1f} mins",
            delta_color="inverse",
        )

    with col2:
        st.metric(
            label="Avg Thermal Loss / Heat",
            value=f"{opt_thermal:.1f} °C",
            delta=f"{thermal_delta:.1f} °C",
            delta_color="inverse",
        )

    with col3:
        st.metric(
            label="Primary Bottleneck",
            value=str(opt_report.get("primary_bottleneck_stage", "N/A")).upper(),
            delta="Paced Scheduling",
            delta_color="off",
        )

    with col4:
        st.metric(
            label="Highest Utilized Unit",
            value=str(opt_report.get("highest_utilized_unit", "N/A")).upper(),
            delta="Optimal Pacing",
            delta_color="off",
        )

    st.markdown("---")

    # Comparative KPI Summary Chart
    kpi_categories = ["Avg Queue Delay (mins)", "Avg Thermal Loss (°C)"]
    baseline_values = [base_avg_delay, base_thermal]
    optimized_values = [opt_avg_delay, opt_thermal]

    fig_kpi = go.Figure()
    fig_kpi.add_trace(
        go.Bar(
            x=kpi_categories,
            y=baseline_values,
            name="Unoptimized Baseline",
            marker_color="#94A3B8",
            text=[f"{v:.1f}" for v in baseline_values],
            textposition="auto",
        )
    )
    fig_kpi.add_trace(
        go.Bar(
            x=kpi_categories,
            y=optimized_values,
            name="MILP Optimized Schedule",
            marker_color="#10B981",
            text=[f"{v:.1f}" for v in optimized_values],
            textposition="auto",
        )
    )

    if enable_capex_scenario and capex_events is not None and capex_opt_report is not None:
        capex_delay = float(capex_events["queue_delay"].mean())
        capex_thermal = float(capex_opt_report.get("avg_thermal_loss_per_heat", 0.0))
        fig_kpi.add_trace(
            go.Bar(
                x=kpi_categories,
                y=[capex_delay, capex_thermal],
                name=f"CapEx Upgrade ({capex_upgrade_unit})",
                marker_color="#3B82F6",
                text=[f"{v:.1f}" for v in [capex_delay, capex_thermal]],
                textposition="auto",
            )
        )

    fig_kpi.update_layout(
        title="Impact of Scheduling & Plant Sizing on Facility Delays and Thermal Loss",
        barmode="group",
        template="plotly_white",
        height=380,
        yaxis_title="Metric Value",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_kpi, width="stretch")


# =============================================================================
# TAB 2: Interactive Gantt Chart
# =============================================================================
with tab2:
    st.subheader("Interactive Heat Lifecycle Gantt Schedule")

    schedule_options = ["MILP Optimized Schedule", "Unoptimized Baseline Schedule"]
    if enable_capex_scenario and capex_events is not None:
        schedule_options.append(f"CapEx Scenario ({capex_upgrade_unit})")

    gantt_schedule_choice = st.radio("Select Schedule View:", schedule_options, horizontal=True)

    if gantt_schedule_choice == "MILP Optimized Schedule":
        selected_events = opt_events
    elif gantt_schedule_choice == "Unoptimized Baseline Schedule":
        selected_events = baseline_events
    else:
        selected_events = capex_events if capex_events is not None else opt_events

    heat_slider_max = min(50, num_heats)
    display_heats = st.slider(
        "Number of Heats to Visualize:",
        min_value=5,
        max_value=heat_slider_max,
        value=min(20, heat_slider_max),
        step=5,
    )

    # Filter events for selected heats
    unique_heats = selected_events["heat_id"].unique()[:display_heats]
    gantt_data = selected_events[selected_events["heat_id"].isin(unique_heats)].copy()

    # Convert simulation minutes to timeline dates
    base_timestamp = pd.Timestamp("2026-01-01 00:00:00")
    gantt_data["start_dt"] = base_timestamp + pd.to_timedelta(gantt_data["start_time"], unit="m")
    gantt_data["end_dt"] = base_timestamp + pd.to_timedelta(gantt_data["end_time"], unit="m")
    gantt_data["stage_upper"] = gantt_data["stage_name"].str.upper()

    fig_gantt = px.timeline(
        gantt_data,
        x_start="start_dt",
        x_end="end_dt",
        y="heat_id",
        color="stage_upper",
        hover_data=["unit_id", "queue_delay", "start_time", "end_time"],
        title=f"SMS-II Heat Movement Across Equipment Stages ({gantt_schedule_choice})",
        color_discrete_map={
            "BOF": STAGE_COLORS["bof"],
            "LRF": STAGE_COLORS["lrf"],
            "VD": STAGE_COLORS["vd"],
            "CCM": STAGE_COLORS["ccm"],
        },
    )
    fig_gantt.update_yaxes(autorange="reversed", title="Heat Batch ID")
    fig_gantt.update_xaxes(title="Simulation Timeline (HH:MM)")
    fig_gantt.update_layout(
        template="plotly_white",
        height=580,
        legend=dict(title="Stage", orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_gantt, width="stretch")


# =============================================================================
# TAB 3: Utilization & Bottleneck Analysis
# =============================================================================
with tab3:
    st.subheader("Equipment Utilization & Stage Queue Analysis")

    col_util, col_dist = st.columns(2)

    with col_util:
        fig_util = go.Figure()
        fig_util.add_trace(
            go.Bar(
                x=util_comparison_df["stage_name"].str.upper(),
                y=util_comparison_df["baseline_utilization"] * 100.0,
                name="Baseline Utilization",
                marker_color="#94A3B8",
                text=[f"{v*100.0:.1f}%" for v in util_comparison_df["baseline_utilization"]],
                textposition="auto",
            )
        )
        fig_util.add_trace(
            go.Bar(
                x=util_comparison_df["stage_name"].str.upper(),
                y=util_comparison_df["optimized_utilization"] * 100.0,
                name="Optimized Utilization",
                marker_color="#2563EB",
                text=[f"{v*100.0:.1f}%" for v in util_comparison_df["optimized_utilization"]],
                textposition="auto",
            )
        )
        fig_util.add_hline(
            y=100.0,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="100% Saturated Capacity",
            annotation_position="top right",
        )
        fig_util.update_layout(
            title="Stage Utilization Rates (U_m)",
            yaxis_title="Utilization (%)",
            xaxis_title="Shop Unit",
            yaxis_range=[0, 115],
            barmode="group",
            template="plotly_white",
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_util, width="stretch")

    with col_dist:
        opt_events_copy = opt_events.copy()
        opt_events_copy["stage_upper"] = opt_events_copy["stage_name"].str.upper()
        fig_box = px.box(
            opt_events_copy,
            x="stage_upper",
            y="queue_delay",
            color="stage_upper",
            title="Queue Delay Distribution by Processing Stage (Optimized)",
            labels={"stage_upper": "Stage", "queue_delay": "Queue Delay (mins)"},
            color_discrete_map={
                "BOF": STAGE_COLORS["bof"],
                "LRF": STAGE_COLORS["lrf"],
                "VD": STAGE_COLORS["vd"],
                "CCM": STAGE_COLORS["ccm"],
            },
        )
        fig_box.update_layout(template="plotly_white", height=420, showlegend=False)
        st.plotly_chart(fig_box, width="stretch")


# =============================================================================
# TAB 4: Schedule Optimization Comparison & CSV Export
# =============================================================================
with tab4:
    st.subheader("Tapping Schedule: Baseline vs. MILP Optimization")

    col_btn, _ = st.columns([1, 2])
    with col_btn:
        csv_data = optimized_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Optimized Schedule (CSV)",
            data=csv_data,
            file_name="sail_sms2_optimized_schedule.csv",
            mime="text/csv",
            type="primary",
        )

    heat_idx = np.arange(1, len(optimized_df) + 1)
    planned_taps = baseline_df["planned_tap_time"].to_numpy()
    opt_taps = optimized_df["optimized_tap_time"].to_numpy()

    fig_schedule = go.Figure()
    fig_schedule.add_trace(
        go.Scatter(
            x=heat_idx,
            y=planned_taps,
            mode="lines+markers",
            name="Unoptimized Planned Tap Time (Fixed 30m pacing)",
            line=dict(color="#EF4444", dash="dash", width=2),
            marker=dict(size=4),
        )
    )
    fig_schedule.add_trace(
        go.Scatter(
            x=heat_idx,
            y=opt_taps,
            mode="lines+markers",
            name="MILP Optimized Tap Time (Shop Bottleneck Paced)",
            line=dict(color="#10B981", width=2.5),
            marker=dict(size=4),
        )
    )
    fig_schedule.update_layout(
        title="BOF Tapping Offset Progression Across Heats",
        xaxis_title="Heat Index",
        yaxis_title="Scheduled Tap Time (mins from start)",
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_schedule, width="stretch")

    # Tap spacing distribution
    opt_diffs = np.diff(opt_taps)
    fig_diffs = px.histogram(
        x=opt_diffs,
        nbins=25,
        title="Distribution of MILP Optimized Tapping Spacing (t_{j+1} - t_j)",
        labels={"x": "Tap Spacing (mins)"},
        color_discrete_sequence=["#6366F1"],
    )
    fig_diffs.update_layout(template="plotly_white", height=320, yaxis_title="Heat Count")
    st.plotly_chart(fig_diffs, width="stretch")
