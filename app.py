import io
import json
import math
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

# ==============================================================================
# Team Nursing by Erica Santos - CAREER VENTURE LAB STAGE 1 STREAMLIT SIMULATOR
# Team: TEAM-NURSING | Course: AP Statistics | Pathway: NUR-4 | Level: Advanced
# Business: Nurse-led health education simulation
# ==============================================================================

st.set_page_config(
    page_title="Team Nursing by Erica Santos | TEAM-NURSING (NUR-4)",
    page_icon="🩺",
    layout="wide",
)

# ------------------------------------------------------------------------------
# MONEY & DETERMINISTIC HELPERS
# ------------------------------------------------------------------------------
TWO_PLACES = Decimal("0.01")


def to_money(value: Any) -> Decimal:
    """Convert numeric or string input into exact 2-decimal USD Decimal."""
    if isinstance(value, Decimal):
        return value.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    return Decimal(str(value)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def fmt_usd(value: Any) -> str:
    d = to_money(value)
    sign = "-" if d < 0 else ""
    return f"{sign}${abs(d):,.2f}"


# ------------------------------------------------------------------------------
# HANDBOOK DEFAULT CONSTANTS (NUR-4 PACKAGE, pp. 47, 71-72, 83-85)
# ------------------------------------------------------------------------------
TEAM_ID = "TEAM-NURSING"
PATHWAY_ID = "NUR-4"
BUSINESS_NAME = "Nurse-led health education simulation"
SELECTED_COURSE = "AP Statistics"
SELECTED_LEVEL = "Advanced"

DEFAULT_CONFIG = {
    "base_price": Decimal("25.00"),
    "D0": 80,
    "staff_hours": 30.0,
    "hours_per_unit": 0.5,
    "venue_seats": 60,
    "no_show_rate": 0.0,
    "satisfaction_mean": 4.0,
    # Startup financing & opening balances (Handbook p. 83)
    "owner_contribution": Decimal("6000.00"),
    "equipment_assets": Decimal("1500.00"),
    "pre_opening_expense": Decimal("500.00"),
    "opening_inventory": Decimal("0.00"),
    "opening_cash": Decimal("4000.00"),  # Post-startup spendable cash
    # Variable costs per attended seat ($5.00 total)
    "var_educator_delivery": Decimal("2.00"),
    "var_materials": Decimal("2.00"),
    "var_cleaning_consumables": Decimal("1.00"),
    # Monthly fixed expenses ($700.00 total)
    "fix_venue": Decimal("250.00"),
    "fix_scheduling_software": Decimal("100.00"),
    "fix_accessibility_support": Decimal("200.00"),
    "fix_admin_insurance": Decimal("150.00"),
    # Additional control fields
    "working_days": 20,
    "random_seed": 2027,
}

FIXTURE_ROWS = [
    {"month": "2027-01", "requested": 80, "capacity_override": 60, "ad_cost": "0.00"},
    {"month": "2027-02", "requested": 88, "capacity_override": 60, "ad_cost": "100.00"},
    {"month": "2027-03", "requested": 72, "capacity_override": 45, "ad_cost": "0.00"},
]


def get_initial_state() -> Dict[str, Any]:
    """Create a fresh baseline state matching the NUR-4 Student Handbook."""
    cfg = {k: (str(v) if isinstance(v, Decimal) else v) for k, v in DEFAULT_CONFIG.items()}
    return {
        "team_id": TEAM_ID,
        "course": SELECTED_COURSE,
        "pathway_id": PATHWAY_ID,
        "business_name": BUSINESS_NAME,
        "selected_level": SELECTED_LEVEL,
        "snapshot_id": "SNAP-NUR4-V1",
        "state_version": 1,
        "simulation_date": "2027-01-01",
        "base_period": "monthly",
        "working_days": 20,
        "currency": "USD",
        "mode": "Normal Mode",
        "level_by_skill": {
            "Study Design & Synthetic Experiment": "Advanced",
            "Two-Proportion Inference & Sensitivity": "Advanced",
        },
        "assumptions": [
            "Fictional general health education workshops only; no clinical care, diagnosis, or real patient data.",
            "All starter values are fictional teaching defaults from the Career Venture Lab Student Handbook (NUR-4).",
            "Simplified accrual accounting with immediate customer payment; taxes, depreciation, and interest disabled at baseline.",
            "Per-seat revenue and variable costs apply ONLY to attended workshop seats after subtracting no-shows.",
        ],
        "sources": [
            "Career Venture Lab Student Handbook (November 2026) - NUR-4 Package & AP Statistics Adapter",
        ],
        "offerings": [
            {
                "offering_id": "OFF-NUR-01",
                "name": "General wellness education workshop",
                "unit": "workshop seat",
                "price": "25.00",
                "demand_rule": "D0 = 80 requested seats/month at $25 baseline",
                "capacity_rule": "min(floor(staff_hours / hours_per_unit), venue_seats)",
                "primary": True,
            },
            {
                "offering_id": "OFF-NUR-02",
                "name": "Caregiver information session",
                "unit": "workshop seat",
                "price": "25.00",
                "demand_rule": "Inactive in Stage 1 baseline (requires separate capacity allocation)",
                "capacity_rule": "Separate allocation required",
                "primary": False,
            },
            {
                "offering_id": "OFF-NUR-03",
                "name": "First-aid awareness demonstration",
                "unit": "workshop seat",
                "price": "25.00",
                "demand_rule": "Inactive in Stage 1 baseline (requires separate capacity allocation)",
                "capacity_rule": "Separate allocation required",
                "primary": False,
            },
        ],
        "funding": [
            {
                "funding_id": "FUND-001",
                "date": "2027-01-01",
                "type": "owner_contribution",
                "amount": "6000.00",
                "notes": "Initial owner equity ($1,500 equipment + $500 pre-opening expense + $4,000 opening cash)",
            }
        ],
        "config": cfg,
        "cash_balance": "4000.00",
        "equipment_balance": "1500.00",
        "debt_balance": "0.00",
        "retained_earnings": "-500.00",
        "ledger": [],
        "processed_run_ids": [],
        "campaigns": [],
        "recommendations": [],
        "decisions": [],
    }


def ensure_state() -> None:
    if "sim_state" not in st.session_state:
        st.session_state.sim_state = get_initial_state()


# ------------------------------------------------------------------------------
# DETERMINISTIC NUR-4 SIMULATION ENGINE (Handbook p. 84)
# ------------------------------------------------------------------------------
def compute_nur_step(
    requested: int,
    price: Decimal,
    staff_hours: float,
    hours_per_unit: float,
    venue_seats: int,
    no_show_rate: float,
    variable_per_unit: Decimal,
    fixed_monthly: Decimal,
    marketing_cost: Decimal = Decimal("0.00"),
    refund_amount: Decimal = Decimal("0.00"),
    loan_cash: Decimal = Decimal("0.00"),
    loan_principal_repaid: Decimal = Decimal("0.00"),
    interest_expense: Decimal = Decimal("0.00"),
    additional_capex: Decimal = Decimal("0.00"),
    new_owner_cash: Decimal = Decimal("0.00"),
    opening_cash: Decimal = Decimal("4000.00"),
    capacity_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute one deterministic monthly NUR-4 simulation calculation."""
    if hours_per_unit <= 0:
        raise ValueError("hours_per_unit must be > 0")
    if requested < 0 or venue_seats < 0 or staff_hours < 0:
        raise ValueError("Quantities, staff_hours, and venue_seats must be nonnegative")
    if not (0.0 <= no_show_rate <= 1.0):
        raise ValueError("no_show_rate must be between 0 and 1")

    staff_cap = math.floor(staff_hours / hours_per_unit)
    derived_capacity = min(staff_cap, int(venue_seats))

    if capacity_override is not None:
        effective_capacity = int(capacity_override)
        bottleneck = "Fixture capacity_override"
    else:
        effective_capacity = derived_capacity
        if staff_cap < venue_seats:
            bottleneck = f"Educator staff hours ({staff_cap} seats max)"
        elif venue_seats < staff_cap:
            bottleneck = f"Venue room seats ({venue_seats} seats max)"
        else:
            bottleneck = f"Balanced educator & venue limit ({derived_capacity} seats)"

    booked = min(int(requested), effective_capacity)
    unserved_demand = max(0, int(requested) - booked)
    attended = math.floor(booked * (1.0 - no_show_rate))
    no_shows = booked - attended
    sold = attended  # Handbook p. 84: sold = attended

    revenue = to_money(price * Decimal(sold))
    net_revenue = to_money(revenue - refund_amount)
    variable_expense = to_money(variable_per_unit * Decimal(sold))
    fixed_expense = to_money(fixed_monthly)
    marketing_expense = to_money(marketing_cost)

    total_operating_expense = to_money(variable_expense + fixed_expense + marketing_expense)
    operating_profit = to_money(net_revenue - total_operating_expense)
    net_profit = to_money(operating_profit - interest_expense)

    ending_cash = to_money(
        opening_cash
        + revenue
        - refund_amount
        - variable_expense
        - fixed_expense
        - marketing_expense
        - interest_expense
        - loan_principal_repaid
        - additional_capex
        + new_owner_cash
        + loan_cash
    )

    educator_hours_used = round(attended * hours_per_unit, 2)
    utilization_pct = round((attended / effective_capacity * 100.0), 1) if effective_capacity > 0 else 0.0

    return {
        "requested": int(requested),
        "staff_capacity": staff_cap,
        "venue_capacity": int(venue_seats),
        "effective_capacity": effective_capacity,
        "bottleneck": bottleneck,
        "booked": booked,
        "unserved_demand": unserved_demand,
        "no_shows": no_shows,
        "attended": attended,
        "sold": sold,
        "revenue": revenue,
        "refund_amount": to_money(refund_amount),
        "net_revenue": net_revenue,
        "variable_expense": variable_expense,
        "fixed_expense": fixed_expense,
        "marketing_expense": marketing_expense,
        "total_expense": to_money(total_operating_expense + interest_expense),
        "operating_profit": operating_profit,
        "net_profit": net_profit,
        "opening_cash": to_money(opening_cash),
        "ending_cash": ending_cash,
        "educator_hours_used": educator_hours_used,
        "utilization_pct": utilization_pct,
    }


def record_step_to_ledger(
    state: Dict[str, Any],
    run_id: str,
    sim_date: str,
    result: Dict[str, Any],
    price: Decimal,
    var_per_unit: Decimal,
    mode_label: str,
    loan_cash: Decimal = Decimal("0.00"),
    loan_principal_repaid: Decimal = Decimal("0.00"),
    interest_expense: Decimal = Decimal("0.00"),
    additional_capex: Decimal = Decimal("0.00"),
    new_owner_cash: Decimal = Decimal("0.00"),
    refund_amount: Decimal = Decimal("0.00"),
) -> Tuple[bool, str]:
    """Commit one approved simulation step with duplicate run_id protection."""
    if run_id in state["processed_run_ids"]:
        return False, f"Duplicate run_id '{run_id}' rejected: no transactions were added."

    v = state["state_version"]
    tx_base = len(state["ledger"]) + 1
    new_txs: List[Dict[str, Any]] = []

    def add_tx(event_type: str, category: str, amount: Decimal, qty: int = 0, u_price: Decimal = Decimal("0.00"), fin_type: str = "operating"):
        nonlocal tx_base
        if amount == Decimal("0.00") and event_type not in ("ZERO_SALES_RECORD",):
            return
        new_txs.append(
            {
                "transaction_id": f"TX-{tx_base:04d}",
                "run_id": run_id,
                "date": sim_date,
                "mode": mode_label,
                "event_type": event_type,
                "category": category,
                "amount": str(to_money(amount)),
                "quantity": qty,
                "unit_price": str(to_money(u_price)),
                "offering_id": "OFF-NUR-01",
                "campaign_id": "CMP-FIXTURE" if event_type == "MARKETING_EXPENSE" else "",
                "financing_type": fin_type,
                "state_version": v,
            }
        )
        tx_base += 1

    if result["sold"] == 0:
        add_tx("ZERO_SALES_RECORD", "Sales (0 attended seats)", Decimal("0.00"), 0, price)
    else:
        add_tx("WORKSHOP_SALES", "Workshop Seat Revenue", result["revenue"], result["sold"], price)

    if refund_amount > 0:
        add_tx("REFUND", "Customer Refund", -refund_amount, 0, Decimal("0.00"))
    if result["variable_expense"] > 0:
        add_tx("VARIABLE_EXPENSE", "Per-Seat Delivery, Materials & Cleaning", -result["variable_expense"], result["sold"], var_per_unit)
    if result["fixed_expense"] > 0:
        add_tx("FIXED_EXPENSE", "Monthly Venue, Software, Accessibility & Insurance", -result["fixed_expense"], 1, result["fixed_expense"])
    if result["marketing_expense"] > 0:
        add_tx("MARKETING_EXPENSE", "Own-Business Advertising Campaign", -result["marketing_expense"], 1, result["marketing_expense"])
    if interest_expense > 0:
        add_tx("INTEREST_EXPENSE", "Loan Interest Expense", -interest_expense, 1, interest_expense, "financing")
    if loan_cash > 0:
        add_tx("LOAN_PROCEEDS", "Simulated Loan Received (Cash & Debt Up)", loan_cash, 1, loan_cash, "financing")
    if loan_principal_repaid > 0:
        add_tx("LOAN_PRINCIPAL", "Loan Principal Repayment (Cash & Debt Down)", -loan_principal_repaid, 1, loan_principal_repaid, "financing")
    if new_owner_cash > 0:
        add_tx("OWNER_CONTRIBUTION", "Additional Owner Contribution", new_owner_cash, 1, new_owner_cash, "equity")
    if additional_capex > 0:
        add_tx("CAPEX", "Equipment Capital Purchase (Asset Up, Cash Down)", -additional_capex, 1, additional_capex, "investing")

    state["ledger"].extend(new_txs)
    state["processed_run_ids"].append(run_id)
    state["cash_balance"] = str(result["ending_cash"])
    state["equipment_balance"] = str(to_money(Decimal(state["equipment_balance"]) + additional_capex))
    state["debt_balance"] = str(to_money(Decimal(state["debt_balance"]) + loan_cash - loan_principal_repaid))
    state["retained_earnings"] = str(to_money(Decimal(state["retained_earnings"]) + result["net_profit"]))
    state["state_version"] = v + 1
    state["snapshot_id"] = f"SNAP-NUR4-V{state['state_version']}"
    state["simulation_date"] = sim_date

    return True, f"Committed {len(new_txs)} ledger entries under run_id '{run_id}'. Advanced to state_version {state['state_version']}."


# ------------------------------------------------------------------------------
# AP STATISTICS DETERMINISTIC SYNTHETIC GENERATOR & INFERENCE (Handbook pp. 71-72)
# ------------------------------------------------------------------------------
@st.cache_data
def generate_ap_stats_experiment(seed: int = 2027) -> pd.DataFrame:
    """Exact deterministic synthetic experiment generator from Handbook p. 72."""
    rng = np.random.default_rng(seed)
    group = np.array(["A"] * 40 + ["B"] * 40)
    success = np.r_[
        rng.permutation([1] * 12 + [0] * 28),
        rng.permutation([1] * 20 + [0] * 20),
    ]
    experiment = pd.DataFrame(
        {
            "prospect_id": [f"P{i:03}" for i in range(1, 81)],
            "message": group,
            "converted": success,
        }
    )
    experiment = experiment.iloc[rng.permutation(80)].reset_index(drop=True)
    return experiment


def compute_two_prop_inference(df: pd.DataFrame, conf_level: float = 0.95) -> Dict[str, Any]:
    """Compute exact two-proportion z-interval and pooled z-test for pB - pA."""
    grp_a = df[df["message"] == "A"]["converted"]
    grp_b = df[df["message"] == "B"]["converted"]
    n_a, n_b = len(grp_a), len(grp_b)
    x_a, x_b = int(grp_a.sum()), int(grp_b.sum())
    p_a = x_a / n_a
    p_b = x_b / n_b
    diff = p_b - p_a

    # Unpooled SE for confidence interval
    se_unpooled = math.sqrt((p_a * (1 - p_a) / n_a) + (p_b * (1 - p_b) / n_b))
    z_star = stats.norm.ppf(1 - (1 - conf_level) / 2)
    ci_low = diff - z_star * se_unpooled
    ci_high = diff + z_star * se_unpooled

    # Pooled SE for two-sided hypothesis test H0: pB = pA
    p_pool = (x_a + x_b) / (n_a + n_b)
    se_pooled = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z_stat = diff / se_pooled if se_pooled > 0 else 0.0
    p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # Large counts check
    large_counts_ok = min(x_a, n_a - x_a, x_b, n_b - x_b) >= 10

    return {
        "n_a": n_a,
        "x_a": x_a,
        "p_a": p_a,
        "n_b": n_b,
        "x_b": x_b,
        "p_b": p_b,
        "diff": diff,
        "se_unpooled": se_unpooled,
        "z_star": z_star,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_pool": p_pool,
        "se_pooled": se_pooled,
        "z_stat": z_stat,
        "p_val": p_val,
        "large_counts_ok": large_counts_ok,
    }


def simulate_two_prop_power(n_per_group: int, p_a: float, p_b: float, alpha: float = 0.05, sims: int = 2000, seed: int = 2027) -> float:
    """Monte Carlo power estimation for two-sided two-proportion pooled z-test."""
    rng = np.random.default_rng(seed)
    x_a = rng.binomial(n_per_group, p_a, size=sims)
    x_b = rng.binomial(n_per_group, p_b, size=sims)
    p1 = x_a / n_per_group
    p2 = x_b / n_per_group
    p_pool = (x_a + x_b) / (2 * n_per_group)
    valid = (p_pool > 0) & (p_pool < 1)
    se = np.zeros(sims)
    se[valid] = np.sqrt(p_pool[valid] * (1 - p_pool[valid]) * (2 / n_per_group))
    z = np.zeros(sims)
    z[valid] = np.abs(p2[valid] - p1[valid]) / se[valid]
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return float(np.mean(z > z_crit))


# ------------------------------------------------------------------------------
# SNAPSHOT EXPORT / IMPORT VALIDATION (Handbook p. 58)
# ------------------------------------------------------------------------------
def validate_and_load_snapshot(raw_text: str, current_state: Dict[str, Any]) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON syntax: {exc}", None

    required = ["team_id", "course", "pathway_id", "snapshot_id", "state_version", "config", "ledger"]
    missing = [k for k in required if k not in data]
    if missing:
        return False, f"Rejected snapshot: missing required fields {missing}.", None

    if data.get("team_id") != TEAM_ID:
        return False, f"Rejected snapshot: team_id '{data.get('team_id')}' does not match '{TEAM_ID}'.", None

    if data.get("pathway_id") != PATHWAY_ID:
        return False, f"Rejected snapshot: pathway_id '{data.get('pathway_id')}' does not match '{PATHWAY_ID}'.", None

    incoming_version = int(data.get("state_version", 0))
    if incoming_version < int(current_state.get("state_version", 1)):
        return (
            False,
            f"Rejected stale snapshot: incoming state_version v{incoming_version} is older than active state_version v{current_state['state_version']}.",
            None,
        )

    return True, f"Snapshot '{data['snapshot_id']}' (v{incoming_version}) validated and restored.", data


def validate_recommendation_import(raw_text: str, current_state: Dict[str, Any]) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    try:
        rec = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON format: {exc}", None

    req_fields = ["role", "snapshot_id", "state_version", "question", "evidence", "method", "results", "alternatives", "uncertainty", "proposed_changes", "checks_needed", "approval_status"]
    missing = [f for f in req_fields if f not in rec]
    if missing:
        return False, f"Rejected AI recommendation: missing required handoff fields {missing}.", None

    if rec.get("team_id") and rec.get("team_id") != TEAM_ID:
        return False, f"Rejected AI recommendation: wrong team_id '{rec.get('team_id')}' (expected '{TEAM_ID}').", None

    rec_ver = int(rec.get("state_version", -1))
    cur_ver = int(current_state.get("state_version", 1))
    if rec_ver != cur_ver:
        return (
            False,
            f"Rejected stale/mismatched AI recommendation: recommendation is for state_version v{rec_ver}, but dashboard is at v{cur_ver}.",
            None,
        )

    rec["approval_status"] = "pending"
    return True, f"Imported {rec['role']} recommendation for v{rec_ver} with status = pending (awaiting human review).", rec


# ------------------------------------------------------------------------------
# APP INITIALIZATION & SIDEBAR NAVIGATION
# ------------------------------------------------------------------------------
ensure_state()
state = st.session_state.sim_state
cfg = state["config"]

with st.sidebar:
    st.title("🩺 Team Nursing by Erica Santos")
    st.caption(f"**Team:** `{state['team_id']}` | **Pathway:** `{state['pathway_id']}`")
    st.caption(f"**Course:** {state['course']} | **Level:** `{state['selected_level']}`")
    st.markdown("---")

    # App Mode Switch (Normal Mode vs Fixture-Test Mode)
    st.subheader("Operating Mode")
    selected_mode = st.radio(
        "Select Simulator Mode:",
        ["Normal Mode", "Fixture-Test Mode"],
        index=0 if state["mode"] == "Normal Mode" else 1,
        help="Normal Mode computes seat capacity from your staff hours and venue seats. Fixture-Test Mode replays monthly_fixture.csv with explicit capacity overrides to verify accounting math.",
    )
    state["mode"] = selected_mode

    if selected_mode == "Fixture-Test Mode":
        st.warning("⚠️ **FIXTURE-TEST MODE ACTIVE**: Capacity is overridden by `monthly_fixture.csv` to verify ledger math. Do not mix fixture runs with Normal Mode runs.")

    st.markdown("---")
    nav = st.radio(
        "Dashboard Modules",
        [
            "1. Overview (Stage 1)",
            "2. Inputs & Funding (Stage 1)",
            "3. Math Skills & Levels (Stage 1)",
            "4. Operations & Ledger (Stage 1)",
            "5. Save, Restore & AI Handoff (Stage 1)",
            "6. Acceptance Tests & Fixtures (Stage 1)",
            "7. Report Center & Marketing [Stage 2 - Planned]",
            "8. Assessments & Cross-Course [Stage 3 - Planned]",
            "9. Optional Storefront [Stage 4 - Planned]",
        ],
    )

    st.markdown("---")
    st.markdown(f"**Snapshot ID:** `{state['snapshot_id']}`")
    st.markdown(f"**State Version:** `v{state['state_version']}`")
    st.markdown(f"**Spendable Cash:** `{fmt_usd(state['cash_balance'])}`")

    if st.button("🔄 Reset Simulation to Baseline", use_container_width=True):
        st.session_state.sim_state = get_initial_state()
        st.rerun()

# Top Banner
st.title(f"Team Nursing by Erica Santos — {BUSINESS_NAME} (`{PATHWAY_ID}`)")
st.info(
    "**Educational Simulation Notice:** Fictional nurse-led health education workshops only. "
    "No medical diagnosis, clinical treatment, or real patient data. All starter figures are fictional teaching assumptions."
)

# Compute live preview (scenario) from current inputs without mutating ledger
var_unit_total = (
    to_money(cfg["var_educator_delivery"])
    + to_money(cfg["var_materials"])
    + to_money(cfg["var_cleaning_consumables"])
)
fix_month_total = (
    to_money(cfg["fix_venue"])
    + to_money(cfg["fix_scheduling_software"])
    + to_money(cfg["fix_accessibility_support"])
    + to_money(cfg["fix_admin_insurance"])
)

preview_res = compute_nur_step(
    requested=int(cfg["D0"]),
    price=to_money(cfg["base_price"]),
    staff_hours=float(cfg["staff_hours"]),
    hours_per_unit=float(cfg["hours_per_unit"]),
    venue_seats=int(cfg["venue_seats"]),
    no_show_rate=float(cfg["no_show_rate"]),
    variable_per_unit=var_unit_total,
    fixed_monthly=fix_month_total,
    opening_cash=to_money(state["cash_balance"]),
)

# ==============================================================================
# MODULE 1: OVERVIEW
# ==============================================================================
if nav == "1. Overview (Stage 1)":
    st.header("Executive Overview & Persistent Math Panel")
    st.write(
        "In plain terms, this home screen shows your clinic education studio's current bank cash, "
        "how many workshop seats you can realistically run this month, and your active AP Statistics model."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Spendable Cash", fmt_usd(state["cash_balance"]), help="Actual cash available in your business bank account.")
    c2.metric("State Version", f"v{state['state_version']}", help="Increases only when you approve and commit a simulation step.")
    c3.metric("Baseline Seat Capacity", f"{preview_res['effective_capacity']} seats/mo", help="Minimum of educator hours limit and physical venue room seats.")
    c4.metric("Projected Monthly Profit", fmt_usd(preview_res["operating_profit"]), help="Scenario estimate based on current unapproved inputs (Revenue minus variable and fixed expenses).")

    st.markdown("---")
    st.subheader("Persistent Math Skills & Challenge Level Panel (`AP Statistics` | `Advanced`)")
    df_exp = generate_ap_stats_experiment(int(cfg["random_seed"]))
    inf = compute_two_prop_inference(df_exp, 0.95)

    m1, m2 = st.columns([1.2, 1])
    with m1:
        st.markdown(
            f"""
            * **Course & Skill:** `{SELECTED_COURSE}` — Two-Proportion Inference, Confidence-Bound Conversion Economics & Power Sensitivity
            * **Teacher-Approved Level:** `{SELECTED_LEVEL}` (changing levels requires teacher approval)
            * **Business Question:** Does invitation Message B increase the proportion of invited learners who attend a fictional health-education workshop compared to Message A, and how does statistical uncertainty affect our monthly workshop budget and seat capacity?
            * **Formula & Variables:**
              * Sample proportions: $\hat{{p}}_A = x_A / n_A = {inf['x_a']}/{inf['n_a']} = {inf['p_a']:.2f}$, $\hat{{p}}_B = x_B / n_b = {inf['x_b']}/{inf['n_b']} = {inf['p_b']:.2f}$
              * Observed difference: $\hat{{p}}_B - \hat{{p}}_A = {inf['diff']:.2f}$ (20 percentage points)
              * 95% Two-Proportion $z$-Interval: $(\hat{{p}}_B - \hat{{p}}_A) \pm z^* \sqrt{{\frac{{\hat{{p}}_A(1-\hat{{p}}_A)}}{{n_A}} + \frac{{\hat{{p}}_B(1-\hat{{p}}_B)}}{{n_B}}}} = [{inf['ci_low']:.4f}, {inf['ci_high']:.4f}]$
              * Pooled $z$-Test ($H_0: p_B = p_A$ vs. $H_a: p_B \neq p_A$): $z = {inf['z_stat']:.4f}$, $p\text{{-value}} = {inf['p_val']:.5f}$
            * **Units & Domain:** Proportions in $[0, 1]$; counts in whole prospects ($n_A = n_B = 40$); workshop seats capped at physical capacity (`{preview_res['effective_capacity']}` seats/month).
            * **Key Assumption:** Synthetic randomized experiment (`experiment.csv`, seed `2027`). Not real market evidence; never auto-changes sales.
            """
        )
    with m2:
        st.markdown("**Snapshot Summary Table (Synthetic Experiment)**")
        summary_df = pd.DataFrame(
            {
                "Message Variant": ["Message A (Control)", "Message B (Variant)", "Difference (B - A)"],
                "Sample Size (n)": [inf["n_a"], inf["n_b"], 80],
                "Attended (x)": [inf["x_a"], inf["x_b"], inf["x_b"] - inf["x_a"]],
                "Conversion Rate": [f"{inf['p_a']:.4f}", f"{inf['p_b']:.4f}", f"{inf['diff']:+.4f}"],
            }
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        st.caption("Interpretation Prompt: Even though Message B converted 20% more prospects in this sample, why does a p-value of 0.06789 (and a 95% CI crossing zero) prevent us from claiming definitive proof at alpha = 0.05?")

# ==============================================================================
# MODULE 2: INPUTS & FUNDING
# ==============================================================================
elif nav == "2. Inputs & Funding (Stage 1)":
    st.header("Inputs, Startup Funding & Editable Cost Lines")
    st.write(
        "Use this screen to inspect or adjust your fictional business assumptions. "
        "**Important accounting rule:** Moving sliders here only previews scenarios—it does **not** change your official bank cash or accounting ledger until you approve and run a month in **Module 4**."
    )

    tab_fund, tab_ops, tab_costs = st.tabs(
        ["Startup Funding & Balance Sheet", "Pricing, Demand & Capacity Inputs", "Variable & Fixed Expense Lines"]
    )

    with tab_fund:
        st.subheader("Startup Financing & Opening Balances (Handbook p. 83)")
        st.write(
            "In everyday terms: Your team starts with **$6,000** in owner funding. You spent **$1,500** on demonstration/accessibility equipment (an asset you own, not a monthly operating expense) and **$500** on one-time pre-opening setup (which starts Retained Earnings at **-$500**), leaving **$4,000** in spendable cash."
        )
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Owner Contribution (Equity)", fmt_usd(cfg["owner_contribution"]))
        f2.metric("Equipment Assets", fmt_usd(cfg["equipment_assets"]))
        f3.metric("Pre-Opening Setup Expense", fmt_usd(cfg["pre_opening_expense"]))
        f4.metric("Post-Startup Opening Cash", fmt_usd(cfg["opening_cash"]))

        st.markdown("**Opening Balance Sheet Check (Assets = Liabilities + Equity):**")
        bs_df = pd.DataFrame(
            {
                "Category": ["Cash", "Equipment Assets", "Total Assets", "Simulated Debt (Liabilities)", "Owner Contribution", "Retained Earnings", "Total Liabilities & Equity"],
                "Amount (USD)": [
                    fmt_usd(state["cash_balance"]),
                    fmt_usd(state["equipment_balance"]),
                    fmt_usd(Decimal(state["cash_balance"]) + Decimal(state["equipment_balance"])),
                    fmt_usd(state["debt_balance"]),
                    fmt_usd(cfg["owner_contribution"]),
                    fmt_usd(state["retained_earnings"]),
                    fmt_usd(Decimal(state["debt_balance"]) + Decimal(cfg["owner_contribution"]) + Decimal(state["retained_earnings"])),
                ],
            }
        )
        st.dataframe(bs_df, use_container_width=True, hide_index=True)

    with tab_ops:
        st.subheader("Workshop Pricing, Demand & Capacity Controls")
        col1, col2 = st.columns(2)
        with col1:
            new_price = st.number_input("Workshop Seat Price ($/seat)", min_value=1.0, max_value=500.0, value=float(cfg["base_price"]), step=1.0)
            new_d0 = st.number_input("Requested Workshop Seats / Month (D0)", min_value=0, max_value=500, value=int(cfg["D0"]), step=1)
            new_no_show = st.slider("No-Show Rate (0.00 = 0%, 0.20 = 20%)", min_value=0.0, max_value=1.0, value=float(cfg["no_show_rate"]), step=0.05)
        with col2:
            new_staff_hours = st.number_input("Educator Staff Hours / Month", min_value=0.0, max_value=500.0, value=float(cfg["staff_hours"]), step=1.0)
            new_hours_per_unit = st.number_input("Educator Hours Required per Seat", min_value=0.1, max_value=10.0, value=float(cfg["hours_per_unit"]), step=0.1)
            new_venue_seats = st.number_input("Physical Venue Room Capacity (Seats/Month)", min_value=0, max_value=500, value=int(cfg["venue_seats"]), step=1)

        cfg["base_price"] = str(to_money(new_price))
        cfg["D0"] = int(new_d0)
        cfg["no_show_rate"] = float(new_no_show)
        cfg["staff_hours"] = float(new_staff_hours)
        cfg["hours_per_unit"] = float(new_hours_per_unit)
        cfg["venue_seats"] = int(new_venue_seats)

        st.markdown("**Live Scenario Capacity Preview (Uncommitted):**")
        st.markdown(
            f"""
            - **Educator Hour Limit:** `floor({cfg['staff_hours']} / {cfg['hours_per_unit']}) = {math.floor(cfg['staff_hours'] / cfg['hours_per_unit'])}` seats
            - **Venue Room Limit:** `{cfg['venue_seats']}` seats
            - **Booked Seats:** `min({cfg['D0']} requested, {preview_res['effective_capacity']} capacity) = {preview_res['booked']}` seats (Unserved demand: `{preview_res['unserved_demand']}`)
            - **Attended & Paid Seats (`sold`):** `floor({preview_res['booked']} * (1 - {cfg['no_show_rate']:.2f})) = {preview_res['attended']}` seats
            """
        )

    with tab_costs:
        st.subheader("Editable Variable & Monthly Fixed Cost Rows")
        c_var, c_fix = st.columns(2)
        with c_var:
            st.markdown("**Variable Costs (Charged per Attended Seat Only)**")
            v1 = st.number_input("Educator Delivery ($/seat)", min_value=0.0, value=float(cfg["var_educator_delivery"]), step=0.5)
            v2 = st.number_input("Workshop Materials ($/seat)", min_value=0.0, value=float(cfg["var_materials"]), step=0.5)
            v3 = st.number_input("Cleaning & Consumables ($/seat)", min_value=0.0, value=float(cfg["var_cleaning_consumables"]), step=0.5)
            cfg["var_educator_delivery"] = str(to_money(v1))
            cfg["var_materials"] = str(to_money(v2))
            cfg["var_cleaning_consumables"] = str(to_money(v3))
            st.success(f"**Total Variable Cost per Attended Seat:** {fmt_usd(to_money(v1) + to_money(v2) + to_money(v3))}")

        with c_fix:
            st.markdown("**Monthly Fixed Costs (Paid Every Month Regardless of Attendance)**")
            fx1 = st.number_input("Venue Rental ($/month)", min_value=0.0, value=float(cfg["fix_venue"]), step=10.0)
            fx2 = st.number_input("Scheduling Software ($/month)", min_value=0.0, value=float(cfg["fix_scheduling_software"]), step=10.0)
            fx3 = st.number_input("Accessibility Support ($/month)", min_value=0.0, value=float(cfg["fix_accessibility_support"]), step=10.0)
            fx4 = st.number_input("Admin & Insurance Assumption ($/month)", min_value=0.0, value=float(cfg["fix_admin_insurance"]), step=10.0)
            cfg["fix_venue"] = str(to_money(fx1))
            cfg["fix_scheduling_software"] = str(to_money(fx2))
            cfg["fix_accessibility_support"] = str(to_money(fx3))
            cfg["fix_admin_insurance"] = str(to_money(fx4))
            st.success(f"**Total Monthly Fixed Cost:** {fmt_usd(to_money(fx1) + to_money(fx2) + to_money(fx3) + to_money(fx4))}")

# ==============================================================================
# MODULE 3: MATH SKILLS & LEVELS (AP STATISTICS - ADVANCED)
# ==============================================================================
elif nav == "3. Math Skills & Levels (Stage 1)":
    st.header("Math Skills & Levels: AP Statistics (Advanced)")
    st.warning(
        "**Synthetic Data Disclosure:** The dataset below (`experiment.csv`, seed `2027`) is a fictional randomized invitation experiment "
        "used for statistical learning. It is **not** your sales ledger and does **not** automatically change workshop sales."
    )

    df_exp = generate_ap_stats_experiment(int(cfg["random_seed"]))
    inf = compute_two_prop_inference(df_exp, 0.95)

    # Top metrics
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Message A Rate (pA)", f"{inf['p_a']:.4f} ({inf['x_a']}/40)")
    k2.metric("Message B Rate (pB)", f"{inf['p_b']:.4f} ({inf['x_b']}/40)")
    k3.metric("Observed Lift (pB - pA)", f"{inf['diff']:+.4f}")
    k4.metric("Two-Sided Pooled p-Value", f"{inf['p_val']:.5f}", delta=f"z = {inf['z_stat']:.4f}", delta_color="off")

    tab_fnd, tab_app, tab_adv, tab_data = st.tabs(
        [
            "1. Foundation: Study Design & Displays",
            "2. Applied: Two-Proportion z-Interval & Test",
            "3. Advanced: Power Sensitivity & Conversion Economics",
            "4. Synthetic Dataset (experiment.csv) & Student Check",
        ]
    )

    with tab_fnd:
        st.subheader("Foundation View: Experimental Design & Distribution")
        st.markdown(
            """
            - **Population & Sample:** 80 fictional prospective workshop attendees randomly assigned (40 to Message A, 40 to Message B).
            - **Explanatory Variable:** Invitation message version (Categorical: A vs. B).
            - **Response Variable:** Whether the invited learner attended a fictional workshop (Categorical: 1 = Converted/Attended, 0 = Did Not Attend).
            - **Scope of Inference:** Because prospects were *randomly assigned* to messages, a statistically significant difference supports a causal effect within this experiment; however, because this is a synthetic teaching sample (not a random sample of a broader city), we cannot generalize to real-world populations.
            """
        )
        fig1, ax1 = plt.subplots(figsize=(7, 3.8))
        rates = [inf["p_a"] * 100, inf["p_b"] * 100]
        bars = ax1.bar(["Message A (12/40)", "Message B (20/40)"], rates, color=["#4A777A", "#2B5B84"], edgecolor="black")
        ax1.set_ylim(0, 70)
        ax1.set_ylabel("Conversion Rate (% Attended)")
        ax1.set_title(f"Synthetic Invitation Experiment Conversion Rates (Snapshot: {state['snapshot_id']})")
        for bar, r in zip(bars, rates):
            ax1.text(bar.get_x() + bar.get_width() / 2, r + 2, f"{r:.1f}%", ha="center", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig1)

        buf1 = io.BytesIO()
        fig1.savefig(buf1, format="png", dpi=150)
        st.download_button(
            "📥 Download Distribution Chart (PNG with Metadata)",
            data=buf1.getvalue(),
            file_name=f"{TEAM_ID}_apstats_distribution_{state['snapshot_id']}.png",
            mime="image/png",
        )

    with tab_app:
        st.subheader("Applied View: Two-Proportion Confidence Interval & Hypothesis Test")
        st.markdown(
            f"""
            **Condition Checks:**
            1. **Random:** Prospects were randomly assigned to Message A ($n_A = 40$) and Message B ($n_B = 40$).
            2. **Independence / 10% Condition:** Random assignment ensures independent trials within the experiment.
            3. **Large Counts:** Successes and failures in both groups are at least 10 ($x_A = 12, n_A - x_A = 28, x_B = 20, n_B - x_B = 20 \ge 10$). **All conditions met.**

            **Inference Results ($p_B - p_A$):**
            * **Unpooled Standard Error (for 95% CI):** `{inf['se_unpooled']:.6f}`
            * **95% Confidence Interval for $p_B - p_A$:** `[{inf['ci_low']:.4f}, {inf['ci_high']:.4f}]` (or `-1.02%` to `+41.02%`)
            * **Pooled Proportion $\hat{{p}}_c$:** `{inf['p_pool']:.4f}` (`32/80`)
            * **Pooled Standard Error (for $H_0: p_B = p_A$):** `{inf['se_pooled']:.6f}`
            * **Test Statistic ($z$):** `{inf['z_stat']:.5f}`
            * **Two-Sided $p$-Value:** `{inf['p_val']:.5f}`
            * **Conclusion at $\alpha = 0.05$:** Because $p = 0.06789 > 0.05$ (and $0$ lies inside the 95% confidence interval), we **fail to reject $H_0$**. Note: Failing to reject $H_0$ does *not* prove $H_0$ is true; sample size ($n=40$ per group) may simply lack statistical power to detect a real 20-percentage-point difference.
            """
        )

    with tab_adv:
        st.subheader("Advanced View: Power / Sample-Size Sensitivity & Conversion Economics")
        st.write(
            "In plain terms: With only 40 people per group, a real +20% improvement can look inconclusive ($p = 0.068$). "
            "Use the interactive controls below to explore (A) how increasing sample size improves statistical power, and "
            "(B) how the 95% confidence interval bounds translate into workshop seat demand and capacity limits."
        )

        adv_c1, adv_c2 = st.columns(2)
        with adv_c1:
            st.markdown("**A. Power & Sample-Size Sensitivity Analysis**")
            sim_n = st.slider("Prospects per Message Group (n)", min_value=20, max_value=250, value=80, step=10)
            sim_alpha = st.selectbox("Significance Level (alpha)", [0.01, 0.05, 0.10], index=1)
            est_power = simulate_two_prop_power(sim_n, 0.30, 0.50, alpha=sim_alpha, sims=2000, seed=int(cfg["random_seed"]))
            st.metric(f"Estimated Power at n = {sim_n}/group", f"{est_power * 100:.1f}%", help="Probability of correctly detecting a true 0.50 vs 0.30 difference.")

            n_grid = [30, 40, 60, 80, 100, 130, 160, 200]
            power_curve = [simulate_two_prop_power(n_val, 0.30, 0.50, alpha=sim_alpha, sims=1500, seed=2027) * 100 for n_val in n_grid]
            fig2, ax2 = plt.subplots(figsize=(6.5, 3.6))
            ax2.plot(n_grid, power_curve, marker="o", linewidth=2, color="#1F4E78", label="Simulated Power Curve (pA=0.30, pB=0.50)")
            ax2.axhline(80, color="#B22222", linestyle="--", label="80% Target Power Threshold")
            ax2.axvline(40, color="#666666", linestyle=":", label="Current Experiment (n=40)")
            ax2.set_xlabel("Sample Size per Group (n)")
            ax2.set_ylabel("Statistical Power (%)")
            ax2.set_ylim(0, 105)
            ax2.set_title(f"Power Sensitivity Curve (alpha={sim_alpha}, Snapshot: {state['snapshot_id']})")
            ax2.legend(fontsize=8)
            plt.tight_layout()
            st.pyplot(fig2)

            buf2 = io.BytesIO()
            fig2.savefig(buf2, format="png", dpi=150)
            st.download_button(
                "📥 Download Power Sensitivity Chart (PNG)",
                data=buf2.getvalue(),
                file_name=f"{TEAM_ID}_apstats_power_{state['snapshot_id']}.png",
                mime="image/png",
            )

        with adv_c2:
            st.markdown("**B. Confidence-Bound Conversion Economics (Scenario Only)**")
            st.caption("Distinguishes a 95% confidence interval for treatment lift from a sales forecast band.")
            invite_reach = st.number_input("Hypothetical Monthly Invitations Sent", min_value=40, max_value=500, value=160, step=20)
            base_rate = inf["p_a"]
            low_rate = max(0.0, base_rate + inf["ci_low"])
            pt_rate = base_rate + inf["diff"]
            high_rate = min(1.0, base_rate + inf["ci_high"])

            cap_now = preview_res["effective_capacity"]
            price_now = to_money(cfg["base_price"])
            var_now = var_unit_total
            fix_now = fix_month_total

            rows_econ = []
            for label, r_est in [
                ("95% CI Lower Bound Lift (-1.02%)", low_rate),
                ("Point Estimate Lift (+20.00%)", pt_rate),
                ("95% CI Upper Bound Lift (+41.02%)", high_rate),
            ]:
                req_seats = math.floor(invite_reach * r_est)
                realized_seats = min(req_seats, cap_now)
                proj_profit = (price_now - var_now) * Decimal(realized_seats) - fix_now
                rows_econ.append(
                    {
                        "CI Scenario": label,
                        "Implied Rate": f"{r_est * 100:.1f}%",
                        "Requested Seats": req_seats,
                        "Realized Seats (Cap 60)": realized_seats,
                        "Projected Profit": fmt_usd(proj_profit),
                    }
                )
            st.dataframe(pd.DataFrame(rows_econ), use_container_width=True, hide_index=True)
            st.info(
                "**Capacity Takeaway:** Even at the point estimate (+20% lift), 160 invitations generate 80 requested seats—which hits our 60-seat capacity ceiling! Expanding outreach without increasing educator hours or venue seats creates unserved demand."
            )

    with tab_data:
        st.subheader("Synthetic Dataset (`experiment.csv`) & Independent Verification")
        st.dataframe(df_exp, use_container_width=True, height=260)
        st.download_button(
            "📥 Download experiment.csv",
            data=df_exp.to_csv(index=False),
            file_name="experiment.csv",
            mime="text/csv",
        )
        st.markdown("**Required Independent Student Calculation Check:**")
        st.text_area(
            "Record your team's manual calculation of SE, z, and p-value (and explain why 95% CI differs from a sales prediction interval):",
            placeholder="Example: Using p_pool = 32/80 = 0.40, SE_pooled = sqrt(0.4*0.6*(1/40 + 1/40)) = sqrt(0.012) = 0.109545...",
            height=100,
        )

# ==============================================================================
# MODULE 4: OPERATIONS & LEDGER
# ==============================================================================
elif nav == "4. Operations & Ledger (Stage 1)":
    st.header("Operations Execution & Dated Transaction Ledger")
    st.write(
        "Here you review the exact step calculation and **explicitly approve** committing a period to your official dated ledger. "
        "Every commit requires a unique `run_id` so accidental double-clicks or page refreshes never duplicate transactions."
    )

    col_left, col_right = st.columns([1.1, 1])
    with col_left:
        st.subheader("Step Execution Controls")
        run_id_input = st.text_input("Unique Run ID (`run_id`)", value=f"RUN-2027-0{state['state_version']}")
        sim_date_input = st.text_input("Simulation Date (YYYY-MM-DD)", value=f"2027-0{min(9, state['state_version'])}-31")

        if state["mode"] == "Fixture-Test Mode":
            st.warning("Mode: **Fixture-Test Mode** — Select a row from `monthly_fixture.csv` to replay.")
            fix_choice = st.selectbox(
                "Select Fixture Month:",
                [f"{r['month']} (req={r['requested']}, cap_override={r['capacity_override']}, ad=${r['ad_cost']})" for r in FIXTURE_ROWS],
            )
            idx = [r["month"] for r in FIXTURE_ROWS].index(fix_choice.split(" ")[0])
            chosen_row = FIXTURE_ROWS[idx]
            step_req = int(chosen_row["requested"])
            step_cap_override = int(chosen_row["capacity_override"])
            step_ad = to_money(chosen_row["ad_cost"])
            sim_date_input = f"{chosen_row['month']}-28"
            run_id_input = f"FIXTURE-{chosen_row['month']}"
        else:
            step_req = int(cfg["D0"])
            step_cap_override = None
            step_ad = st.number_input("Approved Own-Business Campaign Expense ($)", min_value=0.0, value=0.0, step=25.0)
            step_ad = to_money(step_ad)

        with st.expander("Optional Financing, Refund & Capital Equipment Events"):
            st.caption("Loans and owner contributions change cash/debt/equity—never sales revenue. Equipment capex reduces cash and increases equipment assets.")
            opt_loan = to_money(st.number_input("Simulated Loan Proceeds Received ($)", min_value=0.0, value=0.0, step=100.0))
            opt_prin = to_money(st.number_input("Loan Principal Repaid ($)", min_value=0.0, value=0.0, step=50.0))
            opt_int = to_money(st.number_input("Loan Interest Paid ($)", min_value=0.0, value=0.0, step=10.0))
            opt_capex = to_money(st.number_input("Additional Equipment Purchase / CapEx ($)", min_value=0.0, value=0.0, step=100.0))
            opt_refund = to_money(st.number_input("Customer Refunds Issued ($)", min_value=0.0, value=0.0, step=25.0))

        step_preview = compute_nur_step(
            requested=step_req,
            price=to_money(cfg["base_price"]),
            staff_hours=float(cfg["staff_hours"]),
            hours_per_unit=float(cfg["hours_per_unit"]),
            venue_seats=int(cfg["venue_seats"]),
            no_show_rate=float(cfg["no_show_rate"]),
            variable_per_unit=var_unit_total,
            fixed_monthly=fix_month_total,
            marketing_cost=step_ad,
            refund_amount=opt_refund,
            loan_cash=opt_loan,
            loan_principal_repaid=opt_prin,
            interest_expense=opt_int,
            additional_capex=opt_capex,
            opening_cash=to_money(state["cash_balance"]),
            capacity_override=step_cap_override,
        )

    with col_right:
        st.subheader("Pre-Commit Step Audit Summary")
        audit_table = pd.DataFrame(
            {
                "Metric": [
                    "Operating Mode",
                    "Bottleneck",
                    "Requested -> Booked -> Attended (Sold)",
                    "Unserved Demand / No-Shows",
                    "Gross Revenue (Price x Attended)",
                    "Variable Expense ($5 x Attended)",
                    "Fixed Monthly Expense",
                    "Marketing Expense",
                    "Operating Profit",
                    "Net Profit (After Interest)",
                    "Opening Cash -> Closing Cash",
                ],
                "Value": [
                    state["mode"],
                    step_preview["bottleneck"],
                    f"{step_preview['requested']} -> {step_preview['booked']} -> {step_preview['attended']}",
                    f"{step_preview['unserved_demand']} unserved / {step_preview['no_shows']} no-shows",
                    fmt_usd(step_preview["revenue"]),
                    fmt_usd(step_preview["variable_expense"]),
                    fmt_usd(step_preview["fixed_expense"]),
                    fmt_usd(step_preview["marketing_expense"]),
                    fmt_usd(step_preview["operating_profit"]),
                    fmt_usd(step_preview["net_profit"]),
                    f"{fmt_usd(step_preview['opening_cash'])} -> {fmt_usd(step_preview['ending_cash'])}",
                ],
            }
        )
        st.dataframe(audit_table, use_container_width=True, hide_index=True)

        if st.button("✅ Human Approve & Commit Step to Ledger", type="primary", use_container_width=True):
            ok, msg = record_step_to_ledger(
                state=state,
                run_id=run_id_input.strip(),
                sim_date=sim_date_input.strip(),
                result=step_preview,
                price=to_money(cfg["base_price"]),
                var_per_unit=var_unit_total,
                mode_label=state["mode"],
                loan_cash=opt_loan,
                loan_principal_repaid=opt_prin,
                interest_expense=opt_int,
                additional_capex=opt_capex,
                refund_amount=opt_refund,
            )
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    st.markdown("---")
    st.subheader("Dated Event Ledger (Single Source of Truth)")
    if state["ledger"]:
        df_led = pd.DataFrame(state["ledger"])
        st.dataframe(df_led, use_container_width=True)
        st.download_button(
            "📥 Export Ledger as CSV",
            data=df_led.to_csv(index=False),
            file_name=f"{TEAM_ID}_ledger_{state['snapshot_id']}.csv",
            mime="text/csv",
        )
    else:
        st.info("No simulation steps committed yet. Opening cash is $4,000.00.")

# ==============================================================================
# MODULE 5: SAVE, RESTORE & AI HANDOFF
# ==============================================================================
elif nav == "5. Save, Restore & AI Handoff (Stage 1)":
    st.header("Durable JSON Snapshot Save/Restore & Manual AI Handoff")
    st.write(
        "Browser memory resets when a server restarts. Export your **JSON Snapshot** to save your team's progress, "
        "attach it to your external departmental AI assistants (Finance, Operations, Market/Marketing, Independent Reviewer), "
        "and import their proposals below for human review."
    )

    c_save, c_load = st.columns(2)
    with c_save:
        st.subheader("1. Export Current Snapshot (JSON)")
        snap_json = json.dumps(state, indent=2)
        st.download_button(
            f"📥 Download Snapshot JSON ({state['snapshot_id']})",
            data=snap_json,
            file_name=f"{TEAM_ID}_{state['snapshot_id']}.json",
            mime="application/json",
            use_container_width=True,
        )
        with st.expander("View Raw Snapshot JSON"):
            st.code(snap_json, language="json")

    with c_load:
        st.subheader("2. Restore Snapshot JSON")
        uploaded_snap = st.file_uploader("Upload Saved Snapshot (.json)", type=["json"])
        if uploaded_snap is not None:
            raw_content = uploaded_snap.read().decode("utf-8")
            if st.button("Validate & Restore Uploaded Snapshot", use_container_width=True):
                ok, msg, restored = validate_and_load_snapshot(raw_content, state)
                if ok and restored is not None:
                    st.session_state.sim_state = restored
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    st.markdown("---")
    st.subheader("3. Manual AI Assistant Handoff Import (Pending Human Approval)")
    st.caption("Workflow: Manual handoff only (no paid API required). Imported AI proposals always default to `approval_status = pending` and reject wrong team IDs or stale state versions.")
    rec_text = st.text_area(
        "Paste structured JSON recommendation from Finance, Operations, Market/Marketing, or Independent Reviewer:",
        height=160,
        placeholder='{"role": "Finance", "team_id": "TEAM-NURSING", "snapshot_id": "SNAP-NUR4-V1", "state_version": 1, "question": "...", "evidence": [], "method": "...", "results": {}, "alternatives": [], "uncertainty": "...", "proposed_changes": {}, "checks_needed": [], "approval_status": "pending"}',
    )
    if st.button("Import AI Recommendation for Review"):
        ok, msg, rec_obj = validate_recommendation_import(rec_text, state)
        if ok and rec_obj is not None:
            state["recommendations"].append(rec_obj)
            st.success(msg)
        else:
            st.error(msg)

    if state["recommendations"]:
        st.markdown("**Imported AI Recommendations Queue:**")
        for i, r in enumerate(state["recommendations"]):
            with st.expander(f"[{r['approval_status'].upper()}] {r['role']} — {r['question']} (v{r['state_version']})"):
                st.json(r)
                if r["approval_status"] == "pending":
                    b1, b2 = st.columns(2)
                    if b1.button(f"Approve Proposal #{i+1}", key=f"app_{i}"):
                        r["approval_status"] = "approved_by_student"
                        st.rerun()
                    if b2.button(f"Reject Proposal #{i+1}", key=f"rej_{i}"):
                        r["approval_status"] = "rejected_by_student"
                        st.rerun()

# ==============================================================================
# MODULE 6: ACCEPTANCE TESTS & FIXTURES
# ==============================================================================
elif nav == "6. Acceptance Tests & Fixtures (Stage 1)":
    st.header("Stage 1 Acceptance Tests & Handbook Fixture Verification")
    st.write(
        "Run these built-in verification checks to prove that your NUR-4 simulation math, no-show rules, "
        "duplicate protection, version validation, and AP Statistics calculations match the Student Handbook."
    )

    if st.button("▶️ Run All Stage 1 Acceptance Checks Now", type="primary"):
        test_results = []

        # Test 1: 3-Month Fixture Replay (Handbook p. 85)
        cash = Decimal("4000.00")
        expected_fix = [
            ("2027-01", 60, Decimal("1500.00"), Decimal("1000.00"), Decimal("500.00"), Decimal("4500.00")),
            ("2027-02", 60, Decimal("1500.00"), Decimal("1100.00"), Decimal("400.00"), Decimal("4900.00")),
            ("2027-03", 45, Decimal("1125.00"), Decimal("925.00"), Decimal("200.00"), Decimal("5100.00")),
        ]
        fix_ok = True
        fix_detail = []
        for row, exp in zip(FIXTURE_ROWS, expected_fix):
            res = compute_nur_step(
                requested=int(row["requested"]),
                price=Decimal("25.00"),
                staff_hours=30.0,
                hours_per_unit=0.5,
                venue_seats=60,
                no_show_rate=0.0,
                variable_per_unit=Decimal("5.00"),
                fixed_monthly=Decimal("700.00"),
                marketing_cost=to_money(row["ad_cost"]),
                opening_cash=cash,
                capacity_override=int(row["capacity_override"]),
            )
            cash = res["ending_cash"]
            if (
                res["sold"] != exp[1]
                or res["revenue"] != exp[2]
                or res["total_expense"] != exp[3]
                or res["operating_profit"] != exp[4]
                or res["ending_cash"] != exp[5]
            ):
                fix_ok = False
            fix_detail.append(f"{row['month']}: Sold={res['sold']}, Rev={fmt_usd(res['revenue'])}, Profit={fmt_usd(res['operating_profit'])}, Cash={fmt_usd(res['ending_cash'])}")
        test_results.append(("1. NUR-4 3-Month Fixture Replay", "PASS" if fix_ok else "FAIL", " | ".join(fix_detail)))

        # Test 2: Business-Specific No-Show Test (no_show_rate = 0.20)
        ns_res = compute_nur_step(80, Decimal("25.00"), 30.0, 0.5, 60, 0.20, Decimal("5.00"), Decimal("700.00"))
        ns_ok = (
            ns_res["booked"] == 60
            and ns_res["attended"] == 48
            and ns_res["revenue"] == Decimal("1200.00")
            and ns_res["variable_expense"] == Decimal("240.00")
            and ns_res["operating_profit"] == Decimal("260.00")
        )
        test_results.append(
            (
                "2. NUR-4 No-Show Rule (20% no-show)",
                "PASS" if ns_ok else "FAIL",
                f"Booked={ns_res['booked']}, Attended={ns_res['attended']}, Rev={fmt_usd(ns_res['revenue'])}, Var={fmt_usd(ns_res['variable_expense'])}, Profit={fmt_usd(ns_res['operating_profit'])}",
            )
        )

        # Test 3: Zero Sales Test
        z_res = compute_nur_step(0, Decimal("25.00"), 30.0, 0.5, 60, 0.0, Decimal("5.00"), Decimal("700.00"))
        z_ok = z_res["revenue"] == Decimal("0.00") and z_res["variable_expense"] == Decimal("0.00") and z_res["operating_profit"] == Decimal("-700.00")
        test_results.append(("3. Zero-Sales Boundary Check", "PASS" if z_ok else "FAIL", f"Rev={fmt_usd(z_res['revenue'])}, Profit={fmt_usd(z_res['operating_profit'])}"))

        # Test 4: Duplicate run_id protection
        temp_s = get_initial_state()
        ok1, _ = record_step_to_ledger(temp_s, "RUN-DUP-TEST", "2027-01-31", z_res, Decimal("25.00"), Decimal("5.00"), "Normal Mode")
        ok2, msg2 = record_step_to_ledger(temp_s, "RUN-DUP-TEST", "2027-01-31", z_res, Decimal("25.00"), Decimal("5.00"), "Normal Mode")
        dup_ok = ok1 and (not ok2)
        test_results.append(("4. Duplicate run_id Rejection", "PASS" if dup_ok else "FAIL", msg2))

        # Test 5: Stale Version & Wrong Team Rejection
        temp_s["state_version"] = 3
        stale_payload = json.dumps({"team_id": "TEAM-NURSING", "course": "AP Statistics", "pathway_id": "NUR-4", "snapshot_id": "S1", "state_version": 2, "config": {}, "ledger": []})
        wrong_team_payload = json.dumps({"team_id": "TEAM-OTHER", "course": "AP Statistics", "pathway_id": "NUR-4", "snapshot_id": "S3", "state_version": 3, "config": {}, "ledger": []})
        st_ok, st_msg, _ = validate_and_load_snapshot(stale_payload, temp_s)
        wt_ok, wt_msg, _ = validate_and_load_snapshot(wrong_team_payload, temp_s)
        val_ok = (not st_ok) and (not wt_ok)
        test_results.append(("5. Stale Version & Wrong Team Rejection", "PASS" if val_ok else "FAIL", f"{st_msg} | {wt_msg}"))

        # Test 6: AP Statistics Synthetic Experiment Check (Handbook p. 71)
        df_check = generate_ap_stats_experiment(2027)
        inf_check = compute_two_prop_inference(df_check, 0.95)
        stat_ok = (
            len(df_check) == 80
            and abs(inf_check["diff"] - 0.20) < 1e-6
            and abs(inf_check["se_unpooled"] - 0.107238) < 1e-4
            and abs(inf_check["se_pooled"] - 0.109545) < 1e-4
            and abs(inf_check["z_stat"] - 1.82574) < 1e-4
            and abs(inf_check["p_val"] - 0.06789) < 1e-4
        )
        test_results.append(
            (
                "6. AP Statistics Experiment & Inference Tolerances",
                "PASS" if stat_ok else "FAIL",
                f"n={len(df_check)}, diff={inf_check['diff']:.2f}, z={inf_check['z_stat']:.5f}, p={inf_check['p_val']:.5f}, 95% CI=[{inf_check['ci_low']:.4f}, {inf_check['ci_high']:.4f}]",
            )
        )

        res_df = pd.DataFrame(test_results, columns=["Test Case", "Status", "Verification Evidence"])
        st.dataframe(res_df, use_container_width=True, hide_index=True)

# ==============================================================================
# PLANNED STAGES 2, 3, 4 (HONESTLY MARKED UNIMPLEMENTED IN STAGE 1)
# ==============================================================================
elif nav == "7. Report Center & Marketing [Stage 2 - Planned]":
    st.header("Stage 2 Module: Report Center & Costed Marketing Studio")
    st.warning("🚧 **UNIMPLEMENTED IN STAGE 1:** Per the Career Venture Lab build plan, full financial/operations reports (CSV/PDF export), linked P&L visuals, and the costed Marketing Studio unlock in **Stage 2** after Stage 1 tests pass and your team submits its first decision memo.")

elif nav == "8. Assessments & Cross-Course [Stage 3 - Planned]":
    st.header("Stage 3 Module: Snapshot Assessments & Cross-Course Panel")
    st.warning("🚧 **UNIMPLEMENTED IN STAGE 1:** Frozen-snapshot practice assessments, teacher-controlled graded keys, and Cross-Course Connections (e.g., evaluating an official health-education source and revising a fictional flyer) unlock in **Stage 3**.")

elif nav == "9. Optional Storefront [Stage 4 - Planned]":
    st.header("Stage 4 Optional Extension: Demonstration Workshop Storefront")
    st.warning("🚧 **UNIMPLEMENTED IN STAGE 1 (LOWEST PRIORITY):** Optional fictional storefront with simulated checkout tokens (DEMONSTRATION BUSINESS — NO REAL PURCHASES) is built last, only after Stages 1–3 pass approval.")
