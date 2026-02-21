import streamlit as st
import pandas as pd
import sqlite3
import re
import math
import datetime
from pathlib import Path
import am4_engine

# --- CONFIGURATION ---
DB_FILE = "am4_routes.db"

COLUMN_MAPPING = {
    "hub": "Hub",
    "aircraft": "Aircraft",
    "trips_val": "Trips Filter",
    "dest_name": "Destination",
    "dest_iata": "IATA",
    "dest_icao": "ICAO",
    "dest_country": "Country",
    "stop_name": "Stopover",
    "stop_country": "Stop Country",
    "stop_iata": "Stop IATA",
    "cfg_y": "Seats (Y)",
    "cfg_j": "Seats (J)",
    "cfg_f": "Seats (F)",
    "cfg_l": "Cargo (L)",
    "cfg_h": "Cargo (H)",
    "tkt_y": "Tkt (Y)",
    "tkt_j": "Tkt (J)",
    "tkt_f": "Tkt (F)",
    "tkt_l": "Tkt (L)",
    "tkt_h": "Tkt (H)",
    "trips_pd_pa": "Trips/Day",
    "profit_pt": "Profit/Trip",
    "hours_per_trip": "Duration (Hrs)",
    "profit_per_day": "Daily Profit",
    "ci": "CI",
    "contrib_pt": "Contrib/Trip",
    "direct_dist": "Distance (km)",
    "uploaded_at": "Uploaded At",
}

SORT_OPTIONS = {
    "Daily Profit (High → Low)": ("profit_per_day", "DESC"),
    "Profit/Trip (High → Low)": ("profit_pt", "DESC"),
    "CI (High → Low)": ("ci", "DESC"),
    "Duration (Short → Long)": ("hours_per_trip", "ASC"),
    "Distance (Short → Long)": ("direct_dist", "ASC"),
    "Distance (Long → Short)": ("direct_dist", "DESC"),
    "Contrib/Trip (High → Low)": ("contrib_pt", "DESC"),
}

st.set_page_config(page_title="AM4 Route Optimizer", layout="wide", page_icon="✈️")


# --- DATABASE FUNCTIONS ---
def get_connection():
    """Return a sqlite3 connection (use as context manager)."""
    return sqlite3.connect(DB_FILE)


def init_db():
    with get_connection() as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS routes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hub TEXT, aircraft TEXT, trips_val INTEGER,
                dest_id TEXT, dest_name TEXT, dest_iata TEXT, dest_icao TEXT, dest_country TEXT,
                stop_id TEXT, stop_name TEXT, stop_country TEXT, stop_iata TEXT,
                cfg_y INTEGER, cfg_j INTEGER, cfg_f INTEGER,
                cfg_l INTEGER, cfg_h INTEGER,
                tkt_y INTEGER, tkt_j INTEGER, tkt_f INTEGER,
                tkt_l INTEGER, tkt_h INTEGER,
                trips_pd_pa REAL, profit_pt REAL,
                hours_per_trip REAL, profit_per_day REAL,
                ci REAL, contrib_pt REAL, direct_dist REAL,
                uploaded_at TEXT,
                UNIQUE(hub, aircraft, trips_val, dest_id)
            )
        ''')
        # Performance indexes
        conn.execute('CREATE INDEX IF NOT EXISTS idx_profit_day ON routes(profit_per_day DESC)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_profit_trip ON routes(profit_pt DESC)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_hub ON routes(hub)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_aircraft ON routes(aircraft)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_dest_country ON routes(dest_country)')
        conn.commit()


def save_to_db(df):
    """Save DataFrame to DB using INSERT OR REPLACE to handle duplicates."""
    with get_connection() as conn:
        # Normalize column names (dots → underscores)
        df.columns = [c.replace('.', '_') for c in df.columns]

        # Get valid DB columns
        cursor = conn.execute("SELECT * FROM routes LIMIT 0")
        db_columns = [desc[0] for desc in cursor.description]

        # Filter to only valid columns
        valid_columns = [c for c in df.columns if c in db_columns]
        df_to_save = df[valid_columns]

        # Use INSERT OR REPLACE to handle duplicates gracefully
        cols = ", ".join(valid_columns)
        placeholders = ", ".join(["?"] * len(valid_columns))
        sql = f"INSERT OR REPLACE INTO routes ({cols}) VALUES ({placeholders})"

        rows = df_to_save.values.tolist()
        conn.executemany(sql, rows)
        conn.commit()
        return len(rows)


def format_readable_df(df):
    """Rename columns and drop internal IDs for display."""
    df_clean = df.rename(columns=COLUMN_MAPPING)

    drop_cols = ["id", "dest_id", "stop_id"]
    for col in drop_cols:
        if col in df_clean.columns:
            df_clean = df_clean.drop(columns=[col])

    return df_clean


# --- PARSING LOGIC ---
FILENAME_RE = re.compile(
    r"^routes_(?P<hub>[^_]+)_(?P<aircraft>[^_]+)_(?P<trips>\d+)\.csv$",
    re.IGNORECASE
)


def is_cargo_aircraft(aircraft_name: str) -> bool:
    name = re.sub(r"\[.*\]$", "", aircraft_name).strip()
    return bool(name) and name[-1].lower() == "f"


# --- FLEET PLANNER ---
def fleet_planner(df, num_aircraft):
    """
    Greedy fleet planner: pick the top N routes by profit that don't
    share a destination (you can only fly one route per destination).
    """
    selected = []
    used_dests = set()

    for _, row in df.iterrows():
        dest = row.get("dest_name") or row.get("Destination", "")
        if dest not in used_dests:
            selected.append(row)
            used_dests.add(dest)
        if len(selected) >= num_aircraft:
            break

    return pd.DataFrame(selected)


# =============================================
# STREAMLIT UI
# =============================================
st.title("✈️ AM4 Route Database & Optimizer")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🚀 Route Optimizer",
    "📤 Database Manager",
    "🗺️ Fleet Planner",
    "🔬 Static Route Finder",
    "💺 Seat Config Finder",
])

# =============================================
# TAB 2: DATABASE MANAGER
# =============================================
with tab2:
    st.header("Upload Route Data")
    st.caption("Upload CSV files exported from the AM4 Discord bot. "
               "File naming: `routes_<HUB>_<aircraft>_<trips>.csv`")

    uploaded_files = st.file_uploader(
        "Select CSV files", type="csv", accept_multiple_files=True
    )

    col_save, col_reset = st.columns(2)

    with col_save:
        if st.button("💾 Save to Database", type="primary"):
            if uploaded_files:
                init_db()
                total_added = 0
                skipped = 0
                for f in uploaded_files:
                    match = FILENAME_RE.match(f.name)
                    if match:
                        hub = match.group("hub").upper()
                        aircraft = match.group("aircraft").upper()
                        trips_val = int(match.group("trips"))

                        df = pd.read_csv(f)

                        # Compute profit metrics
                        df["trips_pd_pa"] = pd.to_numeric(df["trips_pd_pa"], errors="coerce")
                        df["profit_pt"] = pd.to_numeric(df["profit_pt"], errors="coerce")
                        df = df.dropna(subset=["trips_pd_pa", "profit_pt"])

                        # FIX: Guard against division by zero
                        df = df[df["trips_pd_pa"] != 0]

                        df["hours_per_trip"] = 24.0 / df["trips_pd_pa"]
                        df["profit_per_day"] = df["profit_pt"] * df["trips_pd_pa"]

                        # Import CI and contrib_pt if available
                        for col in ["ci", "contrib_pt", "direct_dist"]:
                            if col in df.columns:
                                df[col] = pd.to_numeric(df[col], errors="coerce")

                        # Add identity info
                        df["hub"] = hub
                        df["aircraft"] = aircraft
                        df["trips_val"] = trips_val
                        df["uploaded_at"] = datetime.datetime.now().isoformat(timespec="seconds")

                        try:
                            count = save_to_db(df)
                            total_added += count
                        except Exception as e:
                            st.error(f"Failed to save {f.name}: {e}")
                    else:
                        skipped += 1

                st.success(f"✅ Saved **{total_added}** routes to database!")
                if skipped:
                    st.warning(f"⚠️ Skipped {skipped} file(s) with unrecognized filenames.")
            else:
                st.warning("Please select files first.")

    with col_reset:
        if st.button("🗑️ Reset Database"):
            if Path(DB_FILE).exists():
                Path(DB_FILE).unlink()
                st.warning("Database deleted. Upload new files to rebuild.")
            else:
                st.info("Database is already empty.")

    # Data freshness indicator
    st.divider()
    if Path(DB_FILE).exists():
        with get_connection() as conn:
            try:
                stats = pd.read_sql("""
                    SELECT 
                        COUNT(*) as total_routes,
                        COUNT(DISTINCT hub) as hubs,
                        COUNT(DISTINCT aircraft) as aircraft_types,
                        MAX(uploaded_at) as last_upload
                    FROM routes
                """, conn)
                if not stats.empty and stats.iloc[0]["total_routes"] > 0:
                    row = stats.iloc[0]
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total Routes", f"{int(row['total_routes']):,}")
                    c2.metric("Hubs", int(row['hubs']))
                    c3.metric("Aircraft Types", int(row['aircraft_types']))
                    c4.metric("Last Upload", row['last_upload'] or "N/A")
            except Exception:
                st.info("No data in database yet.")
    else:
        st.info("No database found. Upload CSV files above.")


# =============================================
# TAB 1: ROUTE OPTIMIZER
# =============================================
with tab1:
    st.header("Find Best Routes")

    if not Path(DB_FILE).exists():
        st.info("Database is empty. Upload CSV files in the **Database Manager** tab first.")
    else:
        with get_connection() as conn:
            # --- FILTERS ---
            st.subheader("🔍 Filters")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                aircraft_list = pd.read_sql("SELECT DISTINCT aircraft FROM routes ORDER BY aircraft", conn)
                sel_aircraft = st.selectbox("Aircraft", ["ALL"] + aircraft_list['aircraft'].tolist())

            with col2:
                hub_list = pd.read_sql("SELECT DISTINCT hub FROM routes ORDER BY hub", conn)
                sel_hub = st.selectbox("Hub", ["ALL"] + hub_list['hub'].tolist())

            with col3:
                country_list = pd.read_sql(
                    "SELECT DISTINCT dest_country FROM routes WHERE dest_country IS NOT NULL ORDER BY dest_country",
                    conn
                )
                sel_country = st.selectbox("Destination Country", ["ALL"] + country_list['dest_country'].tolist())

            with col4:
                top_n = st.number_input("Show Top N", 10, 2000, 50)

            # Advanced filters
            with st.expander("⚙️ Advanced Filters"):
                adv_col1, adv_col2, adv_col3 = st.columns(3)
                with adv_col1:
                    sort_by = st.selectbox("Sort By", list(SORT_OPTIONS.keys()))
                with adv_col2:
                    max_duration = st.number_input("Max Duration (hrs)", 0.0, 24.0, 0.0, step=0.5,
                                                   help="0 = no limit")
                with adv_col3:
                    min_profit = st.number_input("Min Daily Profit ($)", 0, 10_000_000, 0, step=10000,
                                                  help="0 = no limit")

            # --- BUILD QUERY ---
            sort_col, sort_dir = SORT_OPTIONS[sort_by]
            query = "SELECT * FROM routes WHERE 1=1"
            params = []

            if sel_aircraft != "ALL":
                query += " AND aircraft = ?"
                params.append(sel_aircraft)
            if sel_hub != "ALL":
                query += " AND hub = ?"
                params.append(sel_hub)
            if sel_country != "ALL":
                query += " AND dest_country = ?"
                params.append(sel_country)
            if max_duration > 0:
                query += " AND hours_per_trip <= ?"
                params.append(max_duration)
            if min_profit > 0:
                query += " AND profit_per_day >= ?"
                params.append(min_profit)

            query += f" ORDER BY {sort_col} {sort_dir} LIMIT ?"
            params.append(top_n)

            results = pd.read_sql(query, conn, params=params)

            if not results.empty:
                display_df = format_readable_df(results)

                # Conflict detection: warn about duplicate destinations
                if "Destination" in display_df.columns:
                    dup_dests = display_df["Destination"].value_counts()
                    conflicts = dup_dests[dup_dests > 1]
                    if not conflicts.empty:
                        st.warning(
                            f"⚠️ **Route conflicts detected!** {len(conflicts)} destination(s) appear "
                            f"multiple times (different hubs/aircraft). Use the Fleet Planner tab to "
                            f"auto-resolve conflicts."
                        )

                st.subheader(f"✅ Top {len(display_df)} Routes")

                # Build format dict dynamically based on available columns
                style_format = {}
                if "Daily Profit" in display_df.columns:
                    style_format["Daily Profit"] = "${:,.0f}"
                if "Profit/Trip" in display_df.columns:
                    style_format["Profit/Trip"] = "${:,.0f}"
                if "Duration (Hrs)" in display_df.columns:
                    style_format["Duration (Hrs)"] = "{:.2f}h"
                if "Trips/Day" in display_df.columns:
                    style_format["Trips/Day"] = "{:.1f}"
                if "CI" in display_df.columns:
                    style_format["CI"] = "{:.0f}"
                if "Contrib/Trip" in display_df.columns:
                    style_format["Contrib/Trip"] = "{:.2f}"
                if "Distance (km)" in display_df.columns:
                    style_format["Distance (km)"] = "{:,.0f}"

                st.dataframe(
                    display_df.style.format(style_format, na_rep="-"),
                    use_container_width=True,
                    height=600,
                )

                csv = display_df.to_csv(index=False).encode('utf-8')
                st.download_button("📥 Download Filtered Results", csv, "best_routes.csv", "text/csv")

                # --- PROFIT CHART ---
                st.subheader("📊 Daily Profit Distribution")
                if "Daily Profit" in display_df.columns and "Destination" in display_df.columns:
                    chart_df = display_df.head(30).set_index("Destination")[["Daily Profit"]]
                    st.bar_chart(chart_df, horizontal=True)
            else:
                st.info("No routes match the current filters.")


# =============================================
# TAB 3: FLEET PLANNER
# =============================================
with tab3:
    st.header("🗺️ Fleet Planner")
    st.caption(
        "Auto-select the best **N** non-conflicting routes (unique destinations) "
        "to maximize total daily profit for your fleet."
    )

    if not Path(DB_FILE).exists():
        st.info("Database is empty. Upload CSV files in the **Database Manager** tab first.")
    else:
        with get_connection() as conn:
            fp_col1, fp_col2, fp_col3 = st.columns(3)

            with fp_col1:
                fp_aircraft_list = pd.read_sql("SELECT DISTINCT aircraft FROM routes ORDER BY aircraft", conn)
                fp_aircraft = st.selectbox("Aircraft", ["ALL"] + fp_aircraft_list['aircraft'].tolist(),
                                           key="fp_aircraft")
            with fp_col2:
                fp_hub_list = pd.read_sql("SELECT DISTINCT hub FROM routes ORDER BY hub", conn)
                fp_hub = st.selectbox("Hub", ["ALL"] + fp_hub_list['hub'].tolist(), key="fp_hub")
            with fp_col3:
                num_planes = st.number_input("Number of Aircraft", 1, 200, 10, key="fp_num")

            # Build query
            fp_query = "SELECT * FROM routes WHERE 1=1"
            fp_params = []
            if fp_aircraft != "ALL":
                fp_query += " AND aircraft = ?"
                fp_params.append(fp_aircraft)
            if fp_hub != "ALL":
                fp_query += " AND hub = ?"
                fp_params.append(fp_hub)

            fp_query += " ORDER BY profit_per_day DESC"
            fp_results = pd.read_sql(fp_query, conn, params=fp_params)

        if not fp_results.empty:
            if st.button("🚀 Generate Fleet Plan", type="primary"):
                plan = fleet_planner(fp_results, num_planes)

                if not plan.empty:
                    plan_display = format_readable_df(plan)

                    total_daily = plan_display["Daily Profit"].sum() if "Daily Profit" in plan_display.columns else 0

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Routes Selected", len(plan_display))
                    m2.metric("Total Daily Profit", f"${total_daily:,.0f}")
                    m3.metric("Avg Profit/Route", f"${total_daily / len(plan_display):,.0f}" if len(plan_display) else "$0")

                    # Format and display
                    style_format = {}
                    if "Daily Profit" in plan_display.columns:
                        style_format["Daily Profit"] = "${:,.0f}"
                    if "Profit/Trip" in plan_display.columns:
                        style_format["Profit/Trip"] = "${:,.0f}"
                    if "Duration (Hrs)" in plan_display.columns:
                        style_format["Duration (Hrs)"] = "{:.2f}h"
                    if "Trips/Day" in plan_display.columns:
                        style_format["Trips/Day"] = "{:.1f}"
                    if "CI" in plan_display.columns:
                        style_format["CI"] = "{:.0f}"
                    if "Distance (km)" in plan_display.columns:
                        style_format["Distance (km)"] = "{:,.0f}"

                    st.dataframe(
                        plan_display.style.format(style_format, na_rep="-"),
                        use_container_width=True,
                        height=500,
                    )

                    # Profit chart for fleet plan
                    if "Daily Profit" in plan_display.columns and "Destination" in plan_display.columns:
                        st.subheader("📊 Planned Fleet Profit")
                        chart_df = plan_display.set_index("Destination")[["Daily Profit"]]
                        st.bar_chart(chart_df, horizontal=True)

                    csv = plan_display.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Download Fleet Plan", csv, "fleet_plan.csv", "text/csv")
                else:
                    st.warning("No valid non-conflicting routes found.")
        else:
            st.info("No routes match the current filters.")


# =============================================
# TAB 4: STATIC ROUTE FINDER
# =============================================
with tab4:
    st.header("Static Route Finder")
    st.caption(
        "Compute optimal routes using the AM4 static database (3,907 airports, 338 aircraft, "
        "7.6M demand pairs). No CSV upload needed!"
    )

    # Check data files exist
    data_ok = (am4_engine.AIRPORTS_FILE.exists() and
               am4_engine.AIRCRAFT_FILE.exists() and
               am4_engine.ROUTES_FILE.exists())

    if not data_ok:
        st.error(
            "Data files not found! Please ensure `data/airports.parquet`, "
            "`data/aircrafts.parquet`, and `data/routes.parquet` exist."
        )
    else:
        # Load aircraft and airport lists for selectors
        all_airports = am4_engine.load_airports()
        all_aircraft = am4_engine.load_aircraft()

        # Build display labels
        airport_labels = (all_airports["iata"] + " - " + all_airports["name"] +
                          " (" + all_airports["country"] + ")").tolist()
        aircraft_labels = (all_aircraft["shortname"] + " - " + all_aircraft["name"] +
                           " (" + all_aircraft["manufacturer"] + ")").tolist()

        # --- INPUT FORM ---
        st.subheader("Parameters")
        sc1, sc2, sc3 = st.columns(3)

        with sc1:
            sel_hub_idx = st.selectbox(
                "Hub Airport", range(len(airport_labels)),
                format_func=lambda i: airport_labels[i],
                index=airport_labels.index(next(
                    (l for l in airport_labels if l.startswith("HLP")), airport_labels[0]
                )),
                key="static_hub",
            )
            hub_iata = all_airports.iloc[sel_hub_idx]["iata"]

        with sc2:
            sel_ac_idx = st.selectbox(
                "Aircraft", range(len(aircraft_labels)),
                format_func=lambda i: aircraft_labels[i],
                key="static_ac",
            )
            ac_shortname = all_aircraft.iloc[sel_ac_idx]["shortname"]

        with sc3:
            game_mode = st.selectbox("Game Mode", ["easy", "realism"], key="static_mode")

        # Advanced settings
        with st.expander("Advanced Settings"):
            adv1, adv2, adv3, adv4 = st.columns(4)
            with adv1:
                tpd_mode = st.selectbox(
                    "Trips/Day", ["AUTO (maximize)", "1", "2", "3", "4", "5", "6", "8", "10", "12"],
                    key="static_tpd",
                )
                trips_per_day = 0 if tpd_mode.startswith("AUTO") else int(tpd_mode)
            with adv2:
                fuel_price = st.number_input("Fuel Price", 100, 3000, 700, step=50, key="static_fuel")
            with adv3:
                co2_price = st.number_input("CO2 Price", 50, 500, 120, step=10, key="static_co2")
            with adv4:
                top_n = st.number_input("Show Top N", 10, 500, 100, key="static_topn")

            adv5, adv6, adv7 = st.columns(3)
            with adv5:
                ci = st.slider("CI (0-200)", 0, 200, 200, key="static_ci")
            with adv6:
                load_pct = st.slider("Load Factor %", 50, 100, 87, key="static_load")
            with adv7:
                include_stopovers = st.checkbox("Include Stopovers", value=False, key="static_stop",
                                                 help="Stopovers are slow to compute (~30s per route)")

        # --- COMPUTE ---
        if st.button("Compute Routes", type="primary", key="static_compute"):
            with st.spinner(f"Computing routes from {hub_iata} with {ac_shortname}..."):
                try:
                    routes_df = am4_engine.compute_routes(
                        hub_iata=hub_iata,
                        aircraft_shortname=ac_shortname,
                        game_mode=game_mode,
                        trips_per_day=trips_per_day,
                        fuel_price=float(fuel_price),
                        co2_price=float(co2_price),
                        load=load_pct / 100.0,
                        ci=ci,
                        top_n=top_n,
                        include_stopovers=include_stopovers,
                    )
                except Exception as e:
                    st.error(f"Computation error: {e}")
                    routes_df = pd.DataFrame()

            if routes_df is not None and not routes_df.empty:
                # Metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Routes Found", len(routes_df))
                m2.metric("Best Profit/Day", f"${routes_df['profit_per_day'].max():,.0f}")
                m3.metric("Avg Profit/Day", f"${routes_df['profit_per_day'].mean():,.0f}")
                m4.metric("Avg TPD", f"{routes_df['trips_per_day'].mean():.1f}")

                # Rename columns for display
                display_cols = {
                    "hub": "Hub", "aircraft": "Aircraft",
                    "dest_name": "Destination", "dest_country": "Country",
                    "dest_iata": "IATA", "stop_name": "Stopover",
                    "direct_dist": "Distance (km)",
                    "cfg_y": "Seats (Y)", "cfg_j": "Seats (J)", "cfg_f": "Seats (F)",
                    "tkt_y": "Tkt Y", "tkt_j": "Tkt J", "tkt_f": "Tkt F",
                    "flight_time": "Duration (h)", "trips_per_day": "TPD",
                    "income": "Income", "fuel_cost": "Fuel",
                    "co2_cost": "CO2", "profit_pt": "Profit/Trip",
                    "profit_per_day": "Daily Profit", "contribution": "Contrib",
                    "ci": "CI",
                }
                disp = routes_df.rename(columns=display_cols)

                # Drop internal columns
                drop = ["dest_icao", "stop_iata", "full_dist", "dem_y", "dem_j", "dem_f",
                        "acheck_cost", "repair_cost", "num_ac"]
                disp = disp.drop(columns=[c for c in drop if c in disp.columns], errors="ignore")

                st.dataframe(
                    disp.style.format({
                        "Daily Profit": "${:,.0f}",
                        "Profit/Trip": "${:,.0f}",
                        "Income": "${:,.0f}",
                        "Fuel": "${:,.0f}",
                        "CO2": "${:,.0f}",
                        "Duration (h)": "{:.2f}h",
                        "Distance (km)": "{:,.0f}",
                        "Contrib": "{:.2f}",
                    }, na_rep="-"),
                    use_container_width=True,
                    height=600,
                )

                # Profit chart
                st.subheader("Daily Profit Distribution")
                if "Destination" in disp.columns and "Daily Profit" in disp.columns:
                    chart_df = disp.head(30).set_index("Destination")[["Daily Profit"]]
                    st.bar_chart(chart_df, horizontal=True)

                # Download
                csv_data = routes_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Results (CSV)", csv_data,
                    f"routes_{hub_iata}_{ac_shortname}.csv", "text/csv",
                )
            else:
                st.warning("No routes found for the given parameters.")


# =============================================
# TAB 5: SEAT CONFIG FINDER
# =============================================
with tab5:
    st.header("Seat Config Finder")
    st.caption(
        "Find the optimal Y/J/F seat configuration for a specific route. "
        "Shows all 6 configuration algorithms compared side-by-side."
    )

    data_ok2 = (am4_engine.AIRPORTS_FILE.exists() and
                am4_engine.AIRCRAFT_FILE.exists() and
                am4_engine.ROUTES_FILE.exists())

    if not data_ok2:
        st.error("Data files not found! Ensure parquet files exist in `data/`.")
    else:
        all_ap2 = am4_engine.load_airports()
        all_ac2 = am4_engine.load_aircraft()

        ap_labels2 = (all_ap2["iata"] + " - " + all_ap2["name"] +
                      " (" + all_ap2["country"] + ")").tolist()
        ac_labels2 = (all_ac2["shortname"] + " - " + all_ac2["name"] +
                      " (" + all_ac2["manufacturer"] + ")").tolist()

        s1, s2 = st.columns(2)
        with s1:
            hub_idx2 = st.selectbox(
                "Hub Airport", range(len(ap_labels2)),
                format_func=lambda i: ap_labels2[i],
                index=ap_labels2.index(next(
                    (l for l in ap_labels2 if l.startswith("HLP")), ap_labels2[0]
                )),
                key="cfg_hub",
            )
        with s2:
            dest_idx2 = st.selectbox(
                "Destination Airport", range(len(ap_labels2)),
                format_func=lambda i: ap_labels2[i],
                index=min(1, len(ap_labels2) - 1),
                key="cfg_dest",
            )

        s3, s4, s5 = st.columns(3)
        with s3:
            ac_idx2 = st.selectbox(
                "Aircraft", range(len(ac_labels2)),
                format_func=lambda i: ac_labels2[i],
                key="cfg_ac",
            )
        with s4:
            gm2 = st.selectbox("Game Mode", ["easy", "realism"], key="cfg_mode")
        with s5:
            tpd2 = st.number_input("Trips/Day (0 = auto)", 0, 30, 0, key="cfg_tpd")

        with st.expander("Cost Parameters"):
            cp1, cp2, cp3, cp4 = st.columns(4)
            with cp1:
                fp2 = st.number_input("Fuel Price", 100, 3000, 700, step=50, key="cfg_fp")
            with cp2:
                co2p2 = st.number_input("CO2 Price", 50, 500, 120, step=10, key="cfg_co2p")
            with cp3:
                ci2 = st.slider("CI", 0, 200, 200, key="cfg_ci")
            with cp4:
                load2 = st.slider("Load %", 50, 100, 87, key="cfg_load")

        if st.button("Find Config", type="primary", key="cfg_compute"):
            hub_ap = all_ap2.iloc[hub_idx2]
            dest_ap = all_ap2.iloc[dest_idx2]
            ac = all_ac2.iloc[ac_idx2]

            if hub_idx2 == dest_idx2:
                st.error("Hub and destination cannot be the same airport.")
            else:
                with st.spinner("Looking up demand..."):
                    pair = am4_engine.get_demand_pair(int(hub_ap["id"]), int(dest_ap["id"]))

                if pair is None:
                    st.error("No demand data found for this route pair.")
                else:
                    dist = pair["distance"]
                    yd, jd, fd = pair["yd"], pair["jd"], pair["fd"]
                    load_f = load2 / 100.0
                    capacity = int(ac["capacity"])

                    # Route info
                    st.subheader(f"{hub_ap['iata']} -> {dest_ap['iata']}")
                    ri1, ri2, ri3, ri4 = st.columns(4)
                    ri1.metric("Distance", f"{dist:,.1f} km")
                    ri2.metric("Demand Y/J/F", f"{yd} / {jd} / {fd}")
                    ri3.metric("Aircraft", f"{ac['shortname']} (cap {capacity})")
                    ri4.metric("Range", f"{ac['range']:,} km")

                    # Check range
                    if dist > ac["range"]:
                        st.warning(f"Direct distance ({dist:.0f} km) exceeds aircraft range ({ac['range']} km). Stopover needed.")

                    # Flight time
                    ft = am4_engine.calc_flight_time(dist, float(ac["speed"]), gm2, ci2)
                    max_tpd = int(math.floor(24.0 / ft)) if ft > 0 else 1
                    actual_tpd = max_tpd if tpd2 == 0 else min(tpd2, max_tpd)

                    ft1, ft2 = st.columns(2)
                    ft1.metric("Flight Time", f"{ft:.2f} h")
                    ft2.metric("Max Trips/Day", max_tpd)

                    # Adjust demand by tpd and load
                    adj_yd = int(yd / load_f / actual_tpd)
                    adj_jd = int(jd / load_f / actual_tpd)
                    adj_fd = int(fd / load_f / actual_tpd)

                    st.info(f"Using **{actual_tpd} trips/day** -- Adjusted demand per trip: Y={adj_yd}, J={adj_jd}, F={adj_fd}")

                    # Tickets
                    tkt = am4_engine.calc_pax_ticket(dist, gm2)

                    # --- All 6 config algorithms ---
                    st.subheader("Configuration Comparison")
                    algos = [
                        ("FJY", am4_engine._calc_fjy),
                        ("FYJ", am4_engine._calc_fyj),
                        ("JFY", am4_engine._calc_jfy),
                        ("JYF", am4_engine._calc_jyf),
                        ("YFJ", am4_engine._calc_yfj),
                        ("YJF", am4_engine._calc_yjf),
                    ]

                    rows = []
                    for name, fn in algos:
                        cfg = fn(adj_yd, adj_jd, adj_fd, capacity)
                        income = (cfg["cfg_y"] * tkt["tkt_y"] +
                                  cfg["cfg_j"] * tkt["tkt_j"] +
                                  cfg["cfg_f"] * tkt["tkt_f"]) * load_f
                        fuel_c = am4_engine.calc_fuel(dist, float(ac["fuel"]), ci2) * fp2 / 1000
                        co2_c = am4_engine.calc_co2(
                            dist, float(ac["co2"]),
                            cfg["cfg_y"], cfg["cfg_j"], cfg["cfg_f"],
                            load_f, ci2,
                        ) * co2p2 / 1000
                        ack = am4_engine.calc_acheck_cost(int(ac["check_cost"]), ft, int(ac["maint"]), gm2)
                        rep = am4_engine.calc_repair_cost(int(ac["cost"]))
                        profit = income - fuel_c - co2_c - ack - rep

                        # Mark the AUTO-selected algorithm
                        auto_cfg = am4_engine.calc_pax_config(adj_yd, adj_jd, adj_fd, capacity, dist, gm2)
                        is_auto = (name == auto_cfg["algo"])

                        rows.append({
                            "Algorithm": f"{'-> ' if is_auto else ''}{name}{'  (AUTO)' if is_auto else ''}",
                            "Y Seats": cfg["cfg_y"],
                            "J Seats": cfg["cfg_j"],
                            "F Seats": cfg["cfg_f"],
                            "Valid": "Yes" if cfg["valid"] else "No",
                            "Income": income,
                            "Fuel": fuel_c,
                            "CO2": co2_c,
                            "Profit/Trip": profit,
                            "Profit/Day": profit * actual_tpd,
                        })

                    cfg_df = pd.DataFrame(rows)

                    st.dataframe(
                        cfg_df.style.format({
                            "Income": "${:,.0f}",
                            "Fuel": "${:,.0f}",
                            "CO2": "${:,.0f}",
                            "Profit/Trip": "${:,.0f}",
                            "Profit/Day": "${:,.0f}",
                        }, na_rep="-"),
                        use_container_width=True,
                        hide_index=True,
                    )

                    # Ticket prices
                    st.subheader("Ticket Prices")
                    tc1, tc2, tc3 = st.columns(3)
                    tc1.metric("Economy (Y)", f"${tkt['tkt_y']:,}")
                    tc2.metric("Business (J)", f"${tkt['tkt_j']:,}")
                    tc3.metric("First (F)", f"${tkt['tkt_f']:,}")