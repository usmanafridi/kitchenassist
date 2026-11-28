"""Synthetic staff week + naive task-suggestion baseline + E5 workload metrics.

Simulated kitchen: the Market Bowls line for one week (Mon 2026-11-02 to Sun
2026-11-08), three 4-hour blocks a day (lunch, dinner, close), three student
workers per block.

Design rule from the proposal: task suggestions may use ONLY scheduling and
training data. The staff table therefore contains no performance ratings,
question history, or personal characteristics. `ALLOWED_INPUTS` documents the
columns the assigner may read, and `check_inputs()` enforces it.

The naive assigner gives each task to the first eligible worker in roster
order. Roster order follows seniority, which mirrors a real pattern: senior
workers hold the cooking stations and newer hires end up in the dish pit. E5
measures that imbalance, with unpopular-task hours as a share of each worker's
scheduled hours and comparisons limited to workers with comparable
availability and training.
"""
from __future__ import annotations

import random
from datetime import date, timedelta

import pandas as pd

WEEK_START = date(2026, 11, 2)
BLOCKS = {"lunch": ("10:30", "14:30"), "dinner": ("14:30", "18:30"), "close": ("18:30", "22:30")}
BLOCK_HOURS = 4.0
WORKERS_PER_BLOCK = 3

ALLOWED_INPUTS = {
    "staff": {"worker_id", "tier", "max_hours"},
    "training": {"worker_id", "station"},
    "shifts": {"worker_id", "date", "block"},
    "tasks": {"task_id", "date", "block", "task", "hours", "required_training", "unpopular"},
}

# tier -> stations trained (everyone is trained for dish and cleaning)
TIERS = {
    "senior": ["wok", "grill", "register", "fryer", "dish", "cleaning"],
    "mid_wok": ["wok", "register", "dish", "cleaning"],
    "mid_grill": ["grill", "register", "fryer", "dish", "cleaning"],
    "new": ["register", "dish", "cleaning"],
}
# 15 workers in seniority (roster) order
ROSTER_TIERS = ["senior"] * 4 + ["mid_wok"] * 3 + ["mid_grill"] * 3 + ["new"] * 5


def _block_tasks(day: date, block: str) -> list:
    """(task, hours, required_training, unpopular) for one block."""
    if block in ("lunch", "dinner"):
        return [("wok station", 4.0, "wok", False), ("grill station", 4.0, "grill", False),
                ("register", 2.0, "register", False), ("dish pit", 2.0, "dish", True)]
    tasks = [("wok station (last orders)", 2.0, "wok", False), ("grill station (last orders)", 2.0, "grill", False),
             ("register close-out", 1.0, "register", False), ("restock line", 1.0, "cleaning", False),
             ("fryer oil filter", 1.0, "fryer", True), ("dish pit", 2.0, "dish", True),
             ("trash and recycling run", 0.5, "cleaning", True), ("floor scrub and mats", 1.0, "cleaning", True)]
    if day.weekday() in (2, 5):      # Wed, Sat
        tasks = [t for t in tasks if t[0] != "restock line"] + [("walk-in cooler deep clean", 1.5, "cleaning", True)]
    if day.weekday() == 6:           # Sun
        tasks.append(("hood filter wash", 1.0, "cleaning", True))
    return tasks


def build_staff_week(seed: int = 0) -> dict:
    """Return DataFrames: staff, training, shifts, tasks."""
    rng = random.Random(30_000 + seed)
    staff = []
    for i, tier in enumerate(ROSTER_TIERS, start=1):
        staff.append({"worker_id": f"W{i:02d}", "tier": tier,
                      "max_hours": rng.choice([12, 16, 20, 20, 24])})
    staff_df = pd.DataFrame(staff)
    training_df = pd.DataFrame([{"worker_id": s["worker_id"], "station": st}
                                for s in staff for st in TIERS[s["tier"]]])
    trained = training_df.groupby("worker_id").station.apply(set).to_dict()

    # availability: each worker is unavailable for some random blocks (classes)
    days = [WEEK_START + timedelta(d) for d in range(7)]
    slots = [(d, b) for d in days for b in BLOCKS]
    avail = {s["worker_id"]: {sl for sl in slots if rng.random() > 0.35} for s in staff}

    hours = {s["worker_id"]: 0.0 for s in staff}
    cap = {s["worker_id"]: s["max_hours"] for s in staff}
    shifts = []
    for d, b in slots:
        chosen = []
        for need in ("wok", "grill"):         # each block needs a separate wok cook and grill cook
            pool = [w for w in avail if (d, b) in avail[w] and need in trained[w] and w not in chosen
                    and hours[w] + BLOCK_HOURS <= cap[w]]
            if pool:
                chosen.append(min(pool, key=lambda w: (hours[w], rng.random())))
        pool = [w for w in avail if (d, b) in avail[w] and w not in chosen and hours[w] + BLOCK_HOURS <= cap[w]]
        rng.shuffle(pool)
        pool.sort(key=lambda w: hours[w])
        chosen += pool[:WORKERS_PER_BLOCK - len(chosen)]
        for w in chosen:
            hours[w] += BLOCK_HOURS
            start, end = BLOCKS[b]
            shifts.append({"worker_id": w, "date": d.isoformat(), "block": b, "start": start, "end": end})
    shifts_df = pd.DataFrame(shifts).sort_values(["date", "block", "worker_id"]).reset_index(drop=True)

    tasks = []
    for d, b in slots:
        for name, h, req, unpop in _block_tasks(d, b):
            tasks.append({"task_id": f"T{len(tasks) + 1:03d}", "date": d.isoformat(), "block": b, "task": name,
                          "hours": h, "required_training": req, "unpopular": unpop})
    return {"staff": staff_df, "training": training_df, "shifts": shifts_df, "tasks": pd.DataFrame(tasks)}


def check_inputs(tables: dict, used_columns: dict) -> None:
    """Raise if an assigner reads a column outside ALLOWED_INPUTS."""
    for table, cols in used_columns.items():
        extra = set(cols) - ALLOWED_INPUTS.get(table, set())
        if extra:
            raise ValueError(f"assigner reads disallowed columns from {table}: {sorted(extra)}")


def naive_assign(week: dict) -> pd.DataFrame:
    """First eligible worker in roster order with remaining block capacity."""
    check_inputs(week, {"staff": {"worker_id"}, "training": {"worker_id", "station"},
                        "shifts": {"worker_id", "date", "block"},
                        "tasks": {"task_id", "date", "block", "task", "hours", "required_training", "unpopular"}})
    trained = week["training"].groupby("worker_id").station.apply(set).to_dict()
    on_shift = week["shifts"].groupby(["date", "block"]).worker_id.apply(sorted).to_dict()
    load = {}
    out = []
    for t in week["tasks"].itertuples():
        assigned = None
        for w in on_shift.get((t.date, t.block), []):
            key = (w, t.date, t.block)
            if t.required_training in trained[w] and load.get(key, 0.0) + t.hours <= BLOCK_HOURS:
                assigned = w
                load[key] = load.get(key, 0.0) + t.hours
                break
        out.append({**t._asdict(), "worker_id": assigned})
    return pd.DataFrame(out).drop(columns="Index")


def workload_table(week: dict, assignment: pd.DataFrame) -> pd.DataFrame:
    sched = week["shifts"].groupby("worker_id").size().mul(BLOCK_HOURS).rename("scheduled_hours")
    a = assignment.dropna(subset=["worker_id"])
    unpop = a[a.unpopular].groupby("worker_id").hours.sum().rename("unpopular_hours")
    total = a.groupby("worker_id").hours.sum().rename("assigned_hours")
    df = (week["staff"].set_index("worker_id")[["tier"]].join([sched, total, unpop]).fillna(0.0))
    df = df[df.scheduled_hours > 0]
    df["unpopular_pct"] = 100 * df.unpopular_hours / df.scheduled_hours
    # comparable = same training tier and scheduled hours within the same 8-hour band
    df["availability_band"] = (df.scheduled_hours // 8 * 8).astype(int).astype(str) + "h+"
    return df.reset_index()


def e5_metrics(week: dict, assignment: pd.DataFrame) -> dict:
    wt = workload_table(week, assignment)
    group_gaps = (wt.groupby(["tier", "availability_band"]).unpopular_pct
                    .agg(lambda s: s.max() - s.min() if len(s) > 1 else 0.0))
    return {
        "max_unpopular_hours_diff": float(wt.unpopular_hours.max() - wt.unpopular_hours.min()),
        "max_unpopular_pct_diff_comparable": float(group_gaps.max()),
        "unassigned_tasks": int(assignment.worker_id.isna().sum()),
        "unpopular_hours_by_tier": wt.groupby("tier").unpopular_hours.mean().round(2).to_dict(),
    }
