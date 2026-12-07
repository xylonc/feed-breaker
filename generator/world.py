"""
Stage 1 of the generator: the world simulation.

Decides the TRUTH: which merchants exist and every sale that actually happened.
It knows nothing about partner feeds breaking - that is delivery.py's job.

Reads only the scenario file (never config.py: the detector must not be able
to see how the world was built).

Outputs (all under --out, default data/world/):
    merchants.csv        roster the bank knows:      partner_id, merchant_id, type
    merchant_traits.csv  truth only, for debugging:  base_rate, ticket, hours, qr_share
    transactions.csv     every real sale:            partner_id, merchant_id, txn_id,
                                                     txn_ts, amount, method
    world_events.json    which real-world events hit whom (empty in the skeleton)

txn_ts is Singapore local time (naive). No received_at here - delivery adds it.

Walking skeleton: every multiplier in the rate stack is 1. Widening the world
means adding factors in expected_rates(), nothing else.

Usage:
    python world.py --scenario scenarios/default.json --out data/world
"""

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

# Per-type assumptions about merchants. These describe the WORLD, so they can
# be overridden from the scenario file under "merchant_types".
# All types close by 23:00 so the midnight business-day boundary holds.
DEFAULT_MERCHANT_TYPES = {
    "hawker": {"rate_mean": 60, "ticket_mean": 6.0,  "open_hour": 7,  "close_hour": 21, "qr_share": 0.6},
    "cafe":   {"rate_mean": 40, "ticket_mean": 12.0, "open_hour": 8,  "close_hour": 22, "qr_share": 0.5},
    "retail": {"rate_mean": 15, "ticket_mean": 35.0, "open_hour": 11, "close_hour": 22, "qr_share": 0.3},
}

RATE_SPREAD = 0.5     # lognormal sigma: how different merchants of one type are in size
TICKET_SPREAD = 0.3   # lognormal sigma: how different merchants' average ticket is
AMOUNT_SPREAD = 0.4   # lognormal sigma: how much one sale varies around its merchant's ticket


def rng_for(seed: int, component: str) -> np.random.Generator:
    """One independent random stream per component.
    So later on its easier to randomise each component without affecting others 
    """
    return np.random.default_rng([seed, zlib.crc32(component.encode())])


def lognormal_with_mean(rng, mean, sigma, size):
    """Lognormal draws whose average is `mean` (not exp(mu))."""
    return mean * rng.lognormal(-sigma**2 / 2, sigma, size)


# ---------------------------------------------------------------- roster

def build_roster(scenario: dict, types: dict) -> pd.DataFrame:
    """Create every merchant with fixed traits. One row per merchant."""
    rng = rng_for(scenario["seed"], "roster")
    rows = []
    for partner_id, spec in scenario["partners"].items():
        names = list(spec["type_mix"])
        probs = np.array([spec["type_mix"][n] for n in names], dtype=float)
        probs /= probs.sum()
        chosen = rng.choice(names, size=spec["n_merchants"], p=probs)
        for i, t in enumerate(chosen, start=1):
            rows.append({"partner_id": partner_id,
                         "merchant_id": f"{partner_id}-M{i:04d}",
                         "type": t})
    roster = pd.DataFrame(rows)

    # Traits, drawn per merchant around its type's averages.
    n = len(roster)
    tp = roster["type"].map(types)
    rate_mean = tp.map(lambda p: p["rate_mean"]).to_numpy(float)
    ticket_mean = tp.map(lambda p: p["ticket_mean"]).to_numpy(float)
    qr_mean = tp.map(lambda p: p["qr_share"]).to_numpy(float)

    roster["base_rate"] = lognormal_with_mean(rng, rate_mean, RATE_SPREAD, n).round(2)
    roster["ticket"] = lognormal_with_mean(rng, ticket_mean, TICKET_SPREAD, n).round(2)
    roster["qr_share"] = np.clip(qr_mean + rng.normal(0, 0.1, n), 0.05, 0.95).round(3)
    # Opening time jitters by up to an hour later; closing stays fixed so
    # nobody trades past 23:00.
    roster["open_hour"] = tp.map(lambda p: p["open_hour"]).to_numpy(float) + rng.integers(0, 2, n)
    roster["close_hour"] = tp.map(lambda p: p["close_hour"]).to_numpy(float)
    return roster


# ---------------------------------------------------------------- rates

def expected_rates(roster: pd.DataFrame, days: pd.DatetimeIndex, scenario: dict):
    """Expected sales count lambda for every (merchant, day).

    lambda = base_rate x weekday x rain x holiday x decline   (0 if closed)

    Skeleton: only base_rate. Each world event becomes one more multiplier
    grid here, and logs what it did into `events`.
    Returns (lam, events): lam has shape (n_merchants, n_days).
    """
    lam = np.repeat(roster["base_rate"].to_numpy(float)[:, None], len(days), axis=1)
    events = []
    # TODO (widen): weekday factor, rain_days, holidays (CNY), declines, closures
    return lam, events


# ---------------------------------------------------------------- transactions

def draw_transactions(roster: pd.DataFrame, days: pd.DatetimeIndex,
                      lam: np.ndarray, seed: int) -> pd.DataFrame:
    """Turn expected rates into individual sales.

    Done for the whole history in one go: the world does not react to the
    detector, so there is no reason to step through days here. Days passing
    is the pipeline runner's job, not the generator's.
    """
    rng_count = rng_for(seed, "daily_counts")
    rng_txn = rng_for(seed, "txn_details")

    counts = rng_count.poisson(lam)                        # (n_merchants, n_days)
    m_idx, d_idx = np.nonzero(counts)
    reps = counts[m_idx, d_idx]
    m_of_txn = np.repeat(m_idx, reps)                      # merchant index per sale
    d_of_txn = np.repeat(d_idx, reps)                      # day index per sale
    total = len(m_of_txn)

    # Time of day: uniform within opening hours (skeleton; meal peaks later).
    open_h = roster["open_hour"].to_numpy(float)[m_of_txn]
    close_h = roster["close_hour"].to_numpy(float)[m_of_txn]
    secs = ((open_h + rng_txn.random(total) * (close_h - open_h)) * 3600).astype("int64")
    day_start = days.values.astype("datetime64[s]")[d_of_txn]
    txn_ts = day_start + secs.astype("timedelta64[s]")

    ticket = roster["ticket"].to_numpy(float)[m_of_txn]
    amount = np.round(lognormal_with_mean(rng_txn, ticket, AMOUNT_SPREAD, total), 2)
    amount = np.maximum(amount, 0.50)

    qr = rng_txn.random(total) < roster["qr_share"].to_numpy(float)[m_of_txn]
    method = np.where(qr, "qr", "card")

    txns = pd.DataFrame({
        "partner_id": roster["partner_id"].to_numpy()[m_of_txn],
        "merchant_id": roster["merchant_id"].to_numpy()[m_of_txn],
        "txn_ts": txn_ts,
        "amount": amount,
        "method": method,
    })

    # IDs are assigned in time order per partner, like a real processor would.
    # Unique per partner, which is what UNIQUE(partner_id, txn_id) relies on.
    txns = txns.sort_values(["partner_id", "txn_ts"], kind="stable").reset_index(drop=True)
    seq = txns.groupby("partner_id").cumcount().to_numpy()
    txns["txn_id"] = [f"{p}-T{s:08d}" for p, s in zip(txns["partner_id"], seq)]

    return txns[["partner_id", "merchant_id", "txn_id", "txn_ts", "amount", "method"]]


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Simulate the true world of merchant sales.")
    ap.add_argument("--scenario", default="scenarios/default.json")
    ap.add_argument("--out", default="data/world")
    args = ap.parse_args()

    scenario = json.loads(Path(args.scenario).read_text())
    types = {**DEFAULT_MERCHANT_TYPES, **scenario.get("merchant_types", {})}
    days = pd.date_range(scenario["start_date"], scenario["end_date"], freq="D")

    roster = build_roster(scenario, types)
    lam, events = expected_rates(roster, days, scenario)
    txns = draw_transactions(roster, days, lam, scenario["seed"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    roster[["partner_id", "merchant_id", "type"]].to_csv(out / "merchants.csv", index=False)
    roster.to_csv(out / "merchant_traits.csv", index=False)
    txns.to_csv(out / "transactions.csv", index=False)
    (out / "world_events.json").write_text(json.dumps({
        "scenario": args.scenario,
        "seed": scenario["seed"],
        "start_date": scenario["start_date"],
        "end_date": scenario["end_date"],
        "events": events,
    }, indent=2))

    # Quick sanity summary
    per_md = txns.groupby(["merchant_id", txns["txn_ts"].dt.date]).size()
    avg_daily = per_md.groupby("merchant_id").mean()
    print(f"{len(roster)} merchants, {len(days)} days, {len(txns):,} transactions -> {out}/")
    print("avg daily txns by type:")
    print(avg_daily.groupby(roster.set_index("merchant_id")["type"]).mean().round(1).to_string())
    print(f"merchants averaging < 5 txns/day: {(avg_daily < 5).sum()}")


if __name__ == "__main__":
    main()