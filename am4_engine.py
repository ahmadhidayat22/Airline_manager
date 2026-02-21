"""
AM4 Route Computation Engine
============================
Pure-Python route engine using static data from the am4 project.
Data: https://github.com/cathaypacific8747/am4

Computes optimal routes with ticket prices, seat configs, fuel/CO2 costs,
and profit -- entirely offline, no Discord bot needed.
"""

import math
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
AIRPORTS_FILE = DATA_DIR / "airports.parquet"
AIRCRAFT_FILE = DATA_DIR / "aircrafts.parquet"
ROUTES_FILE = DATA_DIR / "routes.parquet"

# ---------------------------------------------------------------------------
# Data loaders (cached)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_airports() -> pd.DataFrame:
    """Load all 3907 airports."""
    df = pd.read_parquet(AIRPORTS_FILE)
    df = df.sort_values("id").reset_index(drop=True)
    return df


@lru_cache(maxsize=1)
def load_aircraft() -> pd.DataFrame:
    """Load all aircraft. Keep only the best engine variant (priority=0)."""
    df = pd.read_parquet(AIRCRAFT_FILE)
    df = df[df["priority"] == 0].reset_index(drop=True)
    return df


def find_airport(query: str) -> pd.Series | None:
    """Find an airport by IATA, ICAO, or name (case-insensitive)."""
    ap = load_airports()
    q = query.strip().upper()
    match = ap[ap["iata"] == q]
    if not match.empty:
        return match.iloc[0]
    match = ap[ap["icao"] == q]
    if not match.empty:
        return match.iloc[0]
    match = ap[ap["name"].str.upper().str.contains(q, na=False)]
    if not match.empty:
        return match.iloc[0]
    return None


def find_aircraft(query: str) -> pd.Series | None:
    """Find aircraft by shortname (e.g. 'atr7250', 'a388', 'b748f')."""
    ac = load_aircraft()
    q = query.strip().lower()
    match = ac[ac["shortname"].str.lower() == q]
    if not match.empty:
        return match.iloc[0]
    match = ac[ac["shortname"].str.lower().str.contains(q, na=False)]
    if not match.empty:
        return match.iloc[0]
    return None


# ---------------------------------------------------------------------------
# Demand matrix
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_airport_count() -> int:
    return len(load_airports())


@lru_cache(maxsize=1)
def _build_id_to_idx() -> dict:
    """Build mapping from airport.id to sequential index for demand lookup."""
    ap = load_airports()
    return {int(aid): idx for idx, aid in enumerate(ap["id"].values)}


@lru_cache(maxsize=1)
def _load_routes_raw():
    """Load the full demand matrix. ~300MB in memory."""
    return pd.read_parquet(ROUTES_FILE)


def _get_flat_idx(idx_a: int, idx_b: int, n: int) -> int:
    """Get flat index for the upper-triangle demand matrix."""
    i, j = min(idx_a, idx_b), max(idx_a, idx_b)
    return i * n - i * (i + 1) // 2 + (j - i - 1)


def get_demand_for_hub(hub_id: int) -> pd.DataFrame:
    """
    Get demand (yd, jd, fd, distance) for all destinations from a hub.

    The demand matrix is stored as upper-triangle pairs.
    """
    ap = load_airports()
    n = len(ap)
    id_to_idx = _build_id_to_idx()
    routes_df = _load_routes_raw()

    if hub_id not in id_to_idx:
        raise ValueError(f"Airport ID {hub_id} not found")

    hub_idx = id_to_idx[hub_id]

    # Pre-compute all flat indices for vectorized lookup
    dest_indices = [i for i in range(n) if i != hub_idx]
    flat_indices = [_get_flat_idx(hub_idx, di, n) for di in dest_indices]

    # Filter valid indices
    max_idx = len(routes_df)
    valid_mask = [fi < max_idx for fi in flat_indices]

    valid_dest_indices = [di for di, v in zip(dest_indices, valid_mask) if v]
    valid_flat_indices = [fi for fi, v in zip(flat_indices, valid_mask) if v]

    # Batch lookup
    route_rows = routes_df.iloc[valid_flat_indices]

    results = []
    for i, dest_idx in enumerate(valid_dest_indices):
        dest_airport = ap.iloc[dest_idx]
        rr = route_rows.iloc[i]
        results.append({
            "dest_idx": dest_idx,
            "dest_id": int(dest_airport["id"]),
            "dest_name": dest_airport["name"],
            "dest_country": dest_airport["country"],
            "dest_iata": dest_airport["iata"],
            "dest_icao": dest_airport["icao"],
            "dest_rwy": int(dest_airport["rwy"]),
            "dest_market": int(dest_airport["market"]),
            "dest_lat": float(dest_airport["lat"]),
            "dest_lng": float(dest_airport["lng"]),
            "yd": int(rr["yd"]),
            "jd": int(rr["jd"]),
            "fd": int(rr["fd"]),
            "distance": float(rr["d"]),
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Game formulas (from am4 C++ source)
# ---------------------------------------------------------------------------

def calc_pax_ticket(distance: float, game_mode: str = "easy"):
    """Compute optimal PAX ticket prices."""
    if game_mode == "easy":
        y = int(1.10 * (0.4 * distance + 170)) - 2
        j = int(1.08 * (0.8 * distance + 560)) - 2
        f = int(1.06 * (1.2 * distance + 1200)) - 2
    else:  # realism
        y = int(1.10 * (0.3 * distance + 150)) - 2
        j = int(1.08 * (0.6 * distance + 500)) - 2
        f = int(1.06 * (0.9 * distance + 1000)) - 2
    return {"tkt_y": y, "tkt_j": j, "tkt_f": f}


def calc_cargo_ticket(distance: float, game_mode: str = "easy"):
    """Compute optimal cargo ticket prices."""
    if game_mode == "easy":
        l_val = math.floor(1.10 * (0.0948283724581252 * distance + 85.2045432642377)) / 100
        h_val = math.floor(1.08 * (0.0689663577640275 * distance + 28.2981124272893)) / 100
    else:
        l_val = math.floor(1.10 * (0.0776321822039374 * distance + 85.0567600367807)) / 100
        h_val = math.floor(1.08 * (0.0517742799409248 * distance + 24.6369915396414)) / 100
    return {"tkt_l": l_val, "tkt_h": h_val}


# ---------------------------------------------------------------------------
# Seat configuration algorithms (exact port from am4 C++)
# ---------------------------------------------------------------------------

def _calc_fjy(yd, jd, fd, capacity):
    """Fill F first, then J, then Y gets remainder."""
    f = min(fd, capacity // 3)
    capacity -= f * 3
    j = min(jd, capacity // 2)
    capacity -= j * 2
    y = capacity  # Y gets all remaining
    valid = y < yd  # remaining demand must exceed remaining seats
    return {"cfg_y": y, "cfg_j": j, "cfg_f": f, "valid": valid, "algo": "FJY"}


def _calc_fyj(yd, jd, fd, capacity):
    """Fill F first, then Y, then J gets remainder."""
    f = min(fd, capacity // 3)
    capacity -= f * 3
    y = min(yd, capacity)
    capacity -= y
    j = capacity // 2
    valid = j < jd
    return {"cfg_y": y, "cfg_j": j, "cfg_f": f, "valid": valid, "algo": "FYJ"}


def _calc_jfy(yd, jd, fd, capacity):
    """Fill J first, then F, then Y gets remainder."""
    j = min(jd, capacity // 2)
    capacity -= j * 2
    f = min(fd, capacity // 3)
    capacity -= f * 3
    y = capacity
    valid = y < yd
    return {"cfg_y": y, "cfg_j": j, "cfg_f": f, "valid": valid, "algo": "JFY"}


def _calc_jyf(yd, jd, fd, capacity):
    """Fill J first, then Y, then F gets remainder."""
    j = min(jd, capacity // 2)
    capacity -= j * 2
    y = min(yd, capacity)
    capacity -= y
    f = capacity // 3
    valid = f < fd
    return {"cfg_y": y, "cfg_j": j, "cfg_f": f, "valid": valid, "algo": "JYF"}


def _calc_yfj(yd, jd, fd, capacity):
    """Fill Y first, then F, then J gets remainder."""
    y = min(yd, capacity)
    capacity -= y
    f = min(fd, capacity // 3)
    capacity -= f * 3
    j = capacity // 2
    valid = j < jd
    return {"cfg_y": y, "cfg_j": j, "cfg_f": f, "valid": valid, "algo": "YFJ"}


def _calc_yjf(yd, jd, fd, capacity):
    """Fill Y first, then J, then F gets remainder."""
    y = min(yd, capacity)
    capacity -= y
    j = min(jd, capacity // 2)
    capacity -= j * 2
    f = capacity // 3
    valid = f < fd
    return {"cfg_y": y, "cfg_j": j, "cfg_f": f, "valid": valid, "algo": "YJF"}


def calc_pax_config(yd: int, jd: int, fd: int, capacity: int,
                    distance: float, game_mode: str = "easy"):
    """
    Compute optimal seat configuration using the distance-based AUTO algorithm.

    The algorithm selects the priority order based on which class generates
    the most revenue per capacity unit at the given distance.
    """
    if game_mode == "easy":
        if distance < 14425:
            return _calc_fjy(yd, jd, fd, capacity)
        elif distance < 14812.5:
            return _calc_fyj(yd, jd, fd, capacity)
        elif distance < 15200:
            return _calc_yfj(yd, jd, fd, capacity)
        else:
            return _calc_yjf(yd, jd, fd, capacity)
    else:  # realism
        if distance < 13888.8888:
            return _calc_fjy(yd, jd, fd, capacity)
        elif distance < 15694.4444:
            return _calc_jfy(yd, jd, fd, capacity)
        elif distance < 17500:
            return _calc_jyf(yd, jd, fd, capacity)
        else:
            return _calc_yjf(yd, jd, fd, capacity)


def calc_flight_time(distance: float, speed: float, game_mode: str = "easy",
                     ci: int = 200) -> float:
    """Compute flight time in hours."""
    mode_mult = 1.5 if game_mode == "easy" else 1.0
    u = speed * mode_mult

    if ci < 200:
        v = u * (0.0035 * ci + 0.3)
    else:
        v = u

    return distance / v


def calc_fuel(distance: float, ac_fuel: float, ci: int = 200,
              fuel_training: float = 0.0) -> float:
    """Compute fuel cost."""
    return (
        (1 - fuel_training / 100.0) *
        math.ceil(distance * 100.0) / 100.0 *
        ac_fuel *
        (ci / 500.0 + 0.6)
    )


def calc_co2(distance: float, ac_co2: float, cfg_y: int, cfg_j: int, cfg_f: int,
             load: float = 0.87, ci: int = 200, co2_training: float = 0.0) -> float:
    """Compute CO2 cost for pax aircraft."""
    return (
        (1 - co2_training / 100.0) *
        (math.ceil(distance * 100.0) / 100.0 * ac_co2 *
         ((cfg_y + cfg_j * 2 + cfg_f * 3) * load) +
         (cfg_y + cfg_j + cfg_f)) *
        (ci / 2000.0 + 0.9)
    )


def calc_acheck_cost(check_cost: int, flight_time: float, maint: int,
                     game_mode: str = "easy") -> float:
    """Compute A-check cost per trip."""
    mode_mult = 1.0 if game_mode == "easy" else 2.0
    game_speed = 1.5 if game_mode == "easy" else 1.0
    return check_cost * mode_mult * math.ceil(flight_time * game_speed) / maint


def calc_repair_cost(ac_cost: int, repair_training: float = 0.0) -> float:
    """Compute repair cost per trip."""
    return ac_cost / 1000.0 * 0.0075 * (1 - 2 * repair_training / 100.0)


def calc_contribution(distance: float, ci: int = 200,
                      game_mode: str = "easy") -> float:
    """Compute contribution per trip."""
    if distance > 10000:
        mult = 0.0048
    elif distance > 6000:
        mult = 0.0032
    else:
        mult = 0.0064

    contrib = min(mult * distance * (3 - ci / 100.0), 152.0)
    if game_mode != "easy":
        contrib *= 1.5
    return contrib * 0.875


# ---------------------------------------------------------------------------
# Stopover finder
# ---------------------------------------------------------------------------

def find_best_stopover(hub_idx: int, dest_idx: int, ac_range: int,
                       ac_rwy: int = 0, game_mode: str = "easy"):
    """
    Find the best (shortest total distance) stopover airport.
    Returns (stopover_airport_row, full_distance) or (None, 0).
    """
    ap = load_airports()
    routes_df = _load_routes_raw()
    n = len(ap)
    max_idx = len(routes_df)

    best_stop = None
    best_dist = 99999.0

    for stop_idx in range(n):
        if stop_idx == hub_idx or stop_idx == dest_idx:
            continue

        # Runway check in realism mode
        if game_mode != "easy" and int(ap.iloc[stop_idx]["rwy"]) < ac_rwy:
            continue

        # Distance hub -> stop
        fi1 = _get_flat_idx(hub_idx, stop_idx, n)
        if fi1 >= max_idx:
            continue
        d1 = float(routes_df.iloc[fi1]["d"])
        if d1 > ac_range or d1 < 100:
            continue

        # Distance stop -> dest
        fi2 = _get_flat_idx(stop_idx, dest_idx, n)
        if fi2 >= max_idx:
            continue
        d2 = float(routes_df.iloc[fi2]["d"])
        if d2 > ac_range or d2 < 100:
            continue

        total = d1 + d2
        if total < best_dist:
            best_dist = total
            best_stop = ap.iloc[stop_idx]

    if best_stop is not None:
        return best_stop, best_dist
    return None, 0.0


# ---------------------------------------------------------------------------
# Single-route demand lookup
# ---------------------------------------------------------------------------

def get_demand_pair(hub_id: int, dest_id: int) -> dict | None:
    """
    Get demand and distance between two specific airports.
    Returns dict with yd, jd, fd, distance or None if not found.
    """
    id_to_idx = _build_id_to_idx()
    routes_df = _load_routes_raw()
    n = _get_airport_count()

    if hub_id not in id_to_idx or dest_id not in id_to_idx:
        return None

    hub_idx = id_to_idx[hub_id]
    dest_idx = id_to_idx[dest_id]

    if hub_idx == dest_idx:
        return None

    fi = _get_flat_idx(hub_idx, dest_idx, n)
    if fi >= len(routes_df):
        return None

    row = routes_df.iloc[fi]
    return {
        "yd": int(row["yd"]),
        "jd": int(row["jd"]),
        "fd": int(row["fd"]),
        "distance": float(row["d"]),
    }


# ---------------------------------------------------------------------------
# Main route computation
# ---------------------------------------------------------------------------

def compute_routes(
    hub_iata: str,
    aircraft_shortname: str,
    game_mode: str = "easy",
    trips_per_day: int = 0,
    fuel_price: float = 700.0,
    co2_price: float = 120.0,
    fuel_training: float = 0.0,
    co2_training: float = 0.0,
    repair_training: float = 0.0,
    load: float = 0.87,
    ci: int = 200,
    top_n: int = 200,
    include_stopovers: bool = True,
) -> pd.DataFrame:
    """
    Compute the best routes from a hub for a given aircraft.

    trips_per_day: 0 = AUTO (maximize trips/day), >0 = fixed trips/day.
    Returns a DataFrame with all route details, sorted by daily profit.
    """
    hub = find_airport(hub_iata)
    if hub is None:
        raise ValueError(f"Airport '{hub_iata}' not found")

    ac = find_aircraft(aircraft_shortname)
    if ac is None:
        raise ValueError(f"Aircraft '{aircraft_shortname}' not found")

    is_cargo = ac["type"] == 2  # type: 0=PAX, 1=VIP, 2=CARGO
    ac_range = int(ac["range"])
    ac_speed = float(ac["speed"])
    ac_capacity = int(ac["capacity"])
    ac_fuel = float(ac["fuel"])
    ac_co2 = float(ac["co2"])
    ac_check_cost = int(ac["check_cost"])
    ac_maint = int(ac["maint"])
    ac_cost = int(ac["cost"])
    ac_rwy = int(ac["rwy"])

    # Get demand for all destinations
    demand = get_demand_for_hub(int(hub["id"]))

    # Filter out too-short routes
    demand = demand[demand["distance"] >= 100]

    # Filter zero-demand routes
    if not is_cargo:
        demand = demand[(demand["yd"] > 0) | (demand["jd"] > 0) | (demand["fd"] > 0)]

    game_speed_mult = 1.5 if game_mode == "easy" else 1.0
    id_to_idx = _build_id_to_idx()
    hub_idx = id_to_idx[int(hub["id"])]

    results = []

    for _, row in demand.iterrows():
        direct_dist = row["distance"]
        needs_stopover = direct_dist > ac_range

        # Max possible distance with stopover is 2 * range
        if direct_dist > 2 * ac_range:
            continue

        # Distance < 100km => skip
        if direct_dist < 100:
            continue

        # Compute flying distance (direct or with stopover)
        stop_name = ""
        stop_iata = ""
        if needs_stopover:
            if not include_stopovers:
                continue
            stop_ap, full_dist = find_best_stopover(
                hub_idx, int(row["dest_idx"]), ac_range, ac_rwy, game_mode
            )
            if stop_ap is None:
                continue
            stop_name = stop_ap["name"]
            stop_iata = stop_ap.get("iata", "")
        else:
            full_dist = direct_dist

        # Runway check (realism only)
        if game_mode != "easy" and row["dest_rwy"] < ac_rwy:
            continue

        # Flight time
        flight_time = calc_flight_time(full_dist, ac_speed, game_mode, ci)
        if flight_time > 24.0:
            continue

        max_tpd = int(math.floor(24.0 / flight_time))
        if trips_per_day == 0:  # AUTO mode
            # Estimate max TPD from demand (from am4 C++ source)
            est_max_tpd_demand = (row["yd"] / load + row["jd"] / load * 2 + row["fd"] / load * 3) / ac_capacity
            actual_tpd = min(max_tpd, int(math.floor(est_max_tpd_demand)))
        else:
            actual_tpd = min(trips_per_day, max_tpd)
        if actual_tpd <= 0:
            continue

        # Adjust demand per trip per aircraft, divided by load
        adj_yd = int(row["yd"] / load / actual_tpd)
        adj_jd = int(row["jd"] / load / actual_tpd)
        adj_fd = int(row["fd"] / load / actual_tpd)

        # Seat configuration (using direct distance for the algorithm selection)
        cfg = calc_pax_config(adj_yd, adj_jd, adj_fd, ac_capacity, direct_dist, game_mode)

        if not cfg["valid"]:
            continue

        # Tickets (based on direct distance, not full stopover distance)
        tkt = calc_pax_ticket(direct_dist, game_mode)

        # Income per trip
        income = (cfg["cfg_y"] * tkt["tkt_y"] +
                  cfg["cfg_j"] * tkt["tkt_j"] +
                  cfg["cfg_f"] * tkt["tkt_f"])

        # Apply load factor to income
        income *= load

        # Costs (based on full distance for fuel/co2)
        fuel = calc_fuel(full_dist, ac_fuel, ci, fuel_training) * fuel_price / 1000.0
        co2 = calc_co2(full_dist, ac_co2, cfg["cfg_y"], cfg["cfg_j"], cfg["cfg_f"],
                       load, ci, co2_training) * co2_price / 1000.0
        acheck = calc_acheck_cost(ac_check_cost, flight_time, ac_maint, game_mode)
        repair = calc_repair_cost(ac_cost, repair_training)

        profit_pt = income - fuel - co2 - acheck - repair
        profit_per_day = profit_pt * actual_tpd

        contrib = calc_contribution(direct_dist, ci, game_mode)

        results.append({
            "hub": hub["iata"],
            "aircraft": ac["shortname"],
            "dest_name": row["dest_name"],
            "dest_country": row["dest_country"],
            "dest_iata": row["dest_iata"],
            "dest_icao": row["dest_icao"],
            "stop_name": stop_name,
            "stop_iata": stop_iata,
            "direct_dist": round(direct_dist, 1),
            "full_dist": round(full_dist, 1),
            "dem_y": row["yd"],
            "dem_j": row["jd"],
            "dem_f": row["fd"],
            "cfg_y": cfg["cfg_y"],
            "cfg_j": cfg["cfg_j"],
            "cfg_f": cfg["cfg_f"],
            "tkt_y": tkt["tkt_y"],
            "tkt_j": tkt["tkt_j"],
            "tkt_f": tkt["tkt_f"],
            "flight_time": round(flight_time, 2),
            "trips_per_day": actual_tpd,
            "num_ac": 1,
            "income": round(income, 2),
            "fuel_cost": round(fuel, 2),
            "co2_cost": round(co2, 2),
            "acheck_cost": round(acheck, 4),
            "repair_cost": round(repair, 4),
            "profit_pt": round(profit_pt, 2),
            "profit_per_day": round(profit_pt * actual_tpd, 2),
            "contribution": round(contrib, 2),
            "ci": ci,
        })

    df = pd.DataFrame(results)
    if df.empty:
        return df

    df = df.sort_values("profit_per_day", ascending=False).head(top_n)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Quick test / CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading data...")
    ap = load_airports()
    ac = load_aircraft()
    print(f"  Airports: {len(ap)}")
    print(f"  Aircraft: {len(ac)}")

    # Test direct routes only (fast), AUTO tpd (0 = auto)
    print("\nComputing DIRECT routes: HLP -> ATR 72-500, Easy, AUTO tpd...")
    df = compute_routes(
        "HLP", "atr7250", game_mode="easy", trips_per_day=0,
        top_n=10, include_stopovers=False,
    )
    if not df.empty:
        print(df[["dest_name", "direct_dist", "cfg_y", "cfg_j", "cfg_f",
                   "trips_per_day", "income", "fuel_cost",
                   "co2_cost", "profit_pt", "profit_per_day"]].to_string())
    else:
        print("No routes found.")
