"""Dashboard for the finished 2010-2019 test. It only reads saved results; it fits nothing.

    .venv-app\\Scripts\\python -m streamlit run app/dashboard.py
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from kerala_rain import dashboard_data as data

NOTICE = "Student research project. Not an official warning. Follow IMD and KSDMA."
FALSE_NAME = "False alarm ratio (share of alerts that were false)"
FALSE_HEAD = "False alarm ratio<br><small>share of alerts that were false</small>"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
RECORD_LOOK = {"IMD": ("#257de0", "circle"), "IMERG": ("#f47230", "square")}
CHANCES = [(0.02, "under 2%", "#cce3fd"), (0.10, "2 to 10%", "#9dc8f7"), (0.30, "10 to 30%", "#519ced"), (0.50, "30 to 50%", "#2370cd"), (1.01, "50% or more", "#0e3d7e")]
SEEN = {data.BOTH: "#0e3d7e", data.IMD_ONLY: "#6aabf1", data.IMERG_ONLY: "#f47230", data.NEITHER: "#efefef", data.UNKNOWN: "#ffffff"}
FIRST, LAST = date(2010, 6, 1), date(2019, 9, 30)
PERIODS = ["2010-2019", "without 2018 and 2019", "2013-2019", *map(str, range(2010, 2020))]
LABEL_SHIFT = {"Alappuzha": -0.3, "Kottayam": 0.05}  # degrees, so the labels do not cover each other
PLOT = {"displayModeBar": False, "scrollZoom": False}
CSS = """<style>
.kr {border-collapse:collapse; width:100%; font-size:.95rem}
.kr th, .kr td {text-align:left; padding:.45rem .5rem; border-bottom:1px solid #e7e7e7; vertical-align:top}
.kr th {font-weight:600; color:#444}
.kr b.big {font-size:1.5rem; font-weight:600; display:block; line-height:1.2}
.kr small {color:#555}
@media (max-width:640px) {.kr {font-size:.8rem} .kr th, .kr td {padding:.4rem .2rem}}
.key {display:flex; flex-wrap:wrap; gap:.3rem .9rem; font-size:.85rem}
.key i {display:inline-block; width:.9rem; height:.9rem; border:1px solid #888; margin-right:.3rem; vertical-align:-2px}
</style>"""

predictions = st.cache_data(data.load_predictions)
table = st.cache_data(data.load_table)
outlines = st.cache_data(data.kerala_outlines)


def pct(x: float, places: int = 1) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:.{places}f}%"


def short(chance: float) -> str:
    return "<1%" if chance < 0.01 else pct(chance, 0)


def key(items: list[tuple[str, str]]) -> str:
    return '<div class="key">' + "".join(f'<span><i style="background:{c}"></i>{t}</span>' for t, c in items) + "</div>"


def html_table(head: list[str], rows: list[list[str]]) -> None:
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    st.html(f'{CSS}<table class="kr"><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr>{body}</table>')


def miss_beside_false(scores: pd.DataFrame, target: float) -> None:
    """The miss rate and the false alarms side by side, for each record."""
    rows = []
    for r in scores[(scores["target"] - target).abs() < 1e-9].to_dict("records"):
        rows.append([f"<b>{r['record']}</b>",
                     (f"<b class='big'>{pct(r['miss_rate_by_episode'])}</b><small>95% interval {pct(r['miss_rate_by_episode_low'])} to {pct(r['miss_rate_by_episode_high'])}."
                      f"<br>Target {pct(target, 0)}: <b>{r['verdict']}</b></small>"),
                     (f"<b class='big'>{pct(r['false_alarm_ratio'])}</b><small>of alerts were false (no heavy rain)."
                      f"<br>{r['false_alarms_per_district_season']:.1f} of the {r['alerts_per_district_season']:.1f} alert days per district per season were false.</small>")])
    html_table(["Judged by", "Miss rate", FALSE_HEAD], rows)


def draw_map(fills: dict[str, str], labels: dict[str, str], hover: dict[str, str]) -> go.Figure:
    fig, places = go.Figure(), outlines()
    for name, p in places.items():
        fig.add_scatter(x=p["lon"], y=p["lat"], mode="lines", fill="toself", fillcolor=fills[name], line={"color": "#ffffff", "width": 1.5}, hoverinfo="skip")
        fig.add_annotation(x=p["x"] + LABEL_SHIFT.get(name, 0), y=p["y"], text=f"{name}<br><b>{labels[name]}</b>", showarrow=False, bgcolor="rgba(255,255,255,0.82)", borderpad=1, font={"size": 10, "color": INK})
    fig.add_scatter(x=[p["x"] for p in places.values()], y=[p["y"] for p in places.values()], mode="markers", marker={"size": 44, "opacity": 0},
                    text=[hover[n] for n in places], hoverinfo="text")
    fig.update_xaxes(visible=False, fixedrange=True)
    fig.update_yaxes(visible=False, fixedrange=True, scaleanchor="x", scaleratio=1.017)
    fig.update_layout(height=600, margin={"l": 0, "r": 0, "t": 0, "b": 0}, showlegend=False, plot_bgcolor="#ffffff", dragmode=False)
    return fig


def go_to(day: date) -> None:
    st.session_state["day"] = min(max(day, FIRST), LAST)


def replay() -> None:
    st.header("Replay a day")
    rows = predictions()
    st.session_state.setdefault("day", data.busiest_day(rows, 2018, 8))
    with st.container(horizontal=True):
        for year in (2018, 2019):
            st.button(f"August {year}", on_click=go_to, args=(data.busiest_day(rows, year, 8),))
        st.button("Previous day", on_click=go_to, args=(st.session_state["day"] - timedelta(days=1),))
        st.button("Next day", on_click=go_to, args=(st.session_state["day"] + timedelta(days=1),))
    day = st.date_input("Rain day (the date the 24 hours END, at 08:30 IST)", key="day", min_value=FIRST, max_value=LAST, format="DD/MM/YYYY")
    st.caption("The August buttons open the day of that month when IMD recorded heavy rain in the most districts. If you type a date, click outside the box to load it.")
    now = data.day_rows(rows, day)
    if now.empty:
        st.warning(f"No saved forecast for {day:%d %b %Y}. The test covers rain days from 1 June to 30 September, 2010 to 2019.")
        return

    when, level = data.times_ist(now.iloc[0]), data.alert_level(table("alert_levels"), day.year)
    st.markdown(f"**Forecast started:** {when['forecast']}  \n**Rain window:** {when['start']} to {when['end']}")
    split = now["records"].isin([data.IMD_ONLY, data.IMERG_ONLY])
    st.markdown(f"**Alerts:** {int(now['alert'].sum())} of {len(now)} districts. **Heavy rain:** IMD recorded it in {int(now['imd'].sum())}, IMERG estimated it in {int(now['imerg'].sum())}.")
    if split.any():
        st.warning(f"The two records disagree in {int(split.sum())} of {len(now)} districts: {', '.join(sorted(now.loc[split, 'district']))}.", icon="⚠️")
    else:
        st.info("The two records agree in every district on this day.")

    by = now.set_index("district")
    hover = {n: (f"{n}<br>Chance {pct(r.chance)}<br>{'ALERT' if r.alert else 'No alert'}<br>IMD {r.imd_max_mm:.1f} mm<br>IMERG {r.imerg_max_mm:.1f} mm<br>Heavy rain: {r.records}") for n, r in by.iterrows()}
    left, right = st.columns(2)
    with left:
        st.subheader("Forecast: chance of heavy rain")
        st.html(CSS + key([(t, c) for _, t, c in CHANCES]) + "<small>▲ = alert</small>")
        fills = {n: next(c for top, _, c in CHANCES if x < top) for n, x in by["chance"].items()}
        st.plotly_chart(draw_map(fills, {n: ("▲ " if r.alert else "") + short(r.chance) for n, r in by.iterrows()}, hover), config=PLOT, key="map_forecast")
    with right:
        st.subheader("Afterwards: which record had heavy rain")
        st.html(CSS + key([(t, SEEN[t]) for t in SEEN if t != data.UNKNOWN or (by["records"] == t).any()]) + "<small>“Only” = the records disagree</small>")
        st.plotly_chart(draw_map({n: SEEN[s] for n, s in by["records"].items()}, by["records"].to_dict(), hover), config=PLOT, key="map_records")

    st.subheader("Every district")
    html_table(["District", "Chance", "Alert", "IMD, mm", "IMERG, mm", "Heavy rain in"],
               [[r.district, pct(r.chance), "▲&nbsp;Yes" if r.alert else "No", f"{r.imd_max_mm:.1f}", f"{r.imerg_max_mm:.1f}", ("≠ " if r.records in (data.IMD_ONLY, data.IMERG_ONLY) else "") + r.records] for r in now.itertuples()])
    st.caption("≠ marks a disagreement. Rain is the highest 0.25 degree grid value in the district. Heavy rain for IMD is 64.5 mm or more. IMERG reads differently over the Western Ghats, "
               "so each district has its own IMERG limit, set on training years to give as many heavy-rain days as IMD. That is why an IMERG value under 64.5 mm can count, or one above it may not.")
    st.subheader("How far to trust an alert")
    st.markdown(f"In {day.year} an alert was given when the chance was **{pct(level)} or more**. That low level is what a 10% miss-rate target needs, and it means alerts are very common. Over all ten test years:")
    miss_beside_false(data.target_scores(table("alert_targets"), PERIODS[0]), data.MAIN_TARGET)


def trade_chart(scores: pd.DataFrame, record: str, target: float) -> go.Figure:
    part = scores[scores["record"] == record]
    x = [pct(t, 0) for t in part["target"]]
    fig = go.Figure()
    for name, column, colour, shape, place in ((FALSE_NAME, "false_alarm_ratio", "#f47230", "diamond", "top center"), ("Miss rate", "miss_rate_by_episode", "#257de0", "circle", "top center")):
        fig.add_scatter(x=x, y=100 * part[column], name=name, mode="lines+markers+text", text=[pct(v, 0) for v in part[column]], textposition=place, textfont={"color": INK, "size": 13},
                        line={"color": colour, "width": 2}, marker={"size": 10, "symbol": shape}, hovertemplate="Target %{x}<br>" + name + " %{y:.1f}%<extra></extra>")
    spot = x.index(pct(target, 0))
    fig.add_vrect(x0=spot - 0.3, x1=spot + 0.3, fillcolor="#efefef", line_width=0, layer="below")
    fig.update_xaxes(title="Target miss rate (shaded = your choice)", type="category", fixedrange=True, color=MUTED)
    fig.update_yaxes(title="Percent", range=[0, 105], gridcolor=GRID, fixedrange=True, color=MUTED)
    fig.update_layout(height=340, margin={"l": 10, "r": 10, "t": 10, "b": 10}, legend={"orientation": "h", "y": 1.15}, plot_bgcolor="#ffffff", dragmode=False)
    return fig


def trade_off() -> None:
    st.header("Misses against false alarms")
    st.info("This explores past results from 2010 to 2019. It does not set an alert level for the future. 10% was fixed as the main target before the test.")
    target = st.select_slider("Target miss rate", [0.05, 0.10, 0.20, 0.30], value=data.MAIN_TARGET, format_func=lambda t: pct(t, 0))
    period = st.selectbox("Years", PERIODS)
    st.caption("Only these four targets were planned and tested, so the slider stops only there.")
    scores = data.target_scores(table("alert_targets"), period)
    miss_beside_false(scores, target)
    now = scores[(scores["target"] - target).abs() < 1e-9]
    st.markdown("\n".join(f"- **{r.record}:** {r.missed:.0f} of {r.events:,} heavy-rain events had no alert ({pct(r.miss_rate)}). An event is one district on one day; these came in {r.episodes} separate rain episodes." for r in now.itertuples()))
    st.markdown("These shares differ from the miss rate above because the miss rate averages the share missed in each rain episode, while this counts all events together.")
    for box, record in zip(st.columns(2), data.RECORDS, strict=True):
        with box:
            st.subheader(f"Judged by {record}")
            st.plotly_chart(trade_chart(scores, record, target), config=PLOT, key=f"trade_{record}")
    st.markdown("**Miss rate** is the average share of each rain episode's events that got no alert. The target is judged on this.  \n"
                "**False alarm ratio** is the share of alerts that were false: an alert was given but there was no heavy rain.")
    st.subheader("All four targets")
    html_table(["Target", "Record", "Miss rate", FALSE_HEAD, "Alert days per district per season"],
               [[pct(r.target, 0), r.record, pct(r.miss_rate_by_episode), pct(r.false_alarm_ratio), f"{r.alerts_per_district_season:.1f} of 122"] for r in scores.itertuples()])


def reliability_chart(bins: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", line={"color": "#8a8a8a", "width": 1}, name="Perfect match", hoverinfo="skip")
    for record, (colour, shape) in RECORD_LOOK.items():
        b = bins[bins["record"] == record]
        fig.add_scatter(x=100 * b["mean_forecast"], y=100 * b["observed"], name=record, mode="lines+markers", line={"color": colour, "width": 2}, customdata=b["count"],
                        marker={"size": 10, "symbol": [shape + "-open" if w else shape for w in b["weak_evidence"]]},
                        hovertemplate=record + "<br>Forecast %{x:.1f}%<br>Happened %{y:.1f}%<br>%{customdata} district-days<extra></extra>")
    fig.update_xaxes(title="Forecast chance (%)", range=[0, 100], gridcolor=GRID, fixedrange=True, color=MUTED)
    fig.update_yaxes(title="How often it happened (%)", range=[0, 100], gridcolor=GRID, fixedrange=True, color=MUTED)
    fig.update_layout(height=420, margin={"l": 10, "r": 10, "t": 10, "b": 10}, legend={"orientation": "h", "y": 1.12}, plot_bgcolor="#ffffff", dragmode=False)
    return fig


def main_rows(name: str) -> pd.DataFrame:
    d = table(name)
    return d[(d["threshold_mm"] == data.LIMIT_MM) & (d["model"] == data.MODEL)]


def trust() -> None:
    st.header("Can we trust it?")
    st.markdown("All results are for the locked test, June to September 2010 to 2019, for heavy rain (64.5 mm or more). IMD and IMERG are scored separately because neither is perfect truth.")
    st.subheader("Misses and false alarms at the 10% target")
    whole = data.target_scores(table("alert_targets"), PERIODS[0])
    miss_beside_false(whole, data.MAIN_TARGET)

    st.subheader("Does a 30% chance mean 30%?")
    bins = main_rows("reliability")
    st.plotly_chart(reliability_chart(bins), config=PLOT, key="reliability")
    st.caption("Above the grey line, heavy rain happened more often than forecast. Below it, less often.")
    wide = bins.pivot(index=["low", "high", "count", "mean_forecast"], columns="record", values="observed").reset_index()
    html_table(["Forecast chance", "District-days", "Average forecast", "Happened, IMD", "Happened, IMERG"],
               [[f"{pct(r.low, 0)} to {pct(r.high, 0)}", f"{r.count:,}" + (" (weak evidence)" if r.count < 20 else ""), pct(r.mean_forecast), pct(r.IMD), pct(r.IMERG)]
                for r in wide.rename(columns={"count": "n"}).assign(count=lambda d: d["n"]).drop(columns="n").itertuples(index=False)])

    st.subheader("Is it better than simpler methods?")
    d = table("differences")
    d = d[(d["threshold_mm"] == data.LIMIT_MM) & (d["scope"] == PERIODS[0]) & (d["model_a"] == data.MODEL)]
    rows = []
    for other, column, words in (("climatology", "skill_vs_climatology", "Usual rate for the time of year"), ("corrected forecast", "skill_vs_corrected", "Simple corrected forecast")):
        skill = data.wider_rows(table("scores"), PERIODS[0], column)
        for record in data.RECORDS:
            s = skill[(skill["record"] == record) & (skill["model"] == data.MODEL)].iloc[0]
            v = d[(d["record"] == record) & (d["model_b"] == other)].iloc[0]
            clear = v["brier_verdict_wider"] == "clear"
            rows.append([words, record, f"{pct(s[column])} <small>({pct(s[f'{column}_low'])} to {pct(s[f'{column}_high'])})</small>",
                         ("clearly better" if v["brier_a_minus_b"] < 0 else "clearly worse") if clear else "no clear difference"])
    html_table(["Compared with", "Judged by", "Brier skill (95% interval)", "Result"], rows)
    st.caption("Brier skill: 0% is no better than the method it is compared with, 100% is perfect. The gain over the simple corrected forecast is small and is not clear against IMERG.")

    st.subheader("How much evidence is there?")
    s = main_rows("scores")
    s = s[(s["scope"] == PERIODS[0]) & (s["block_weeks"] == 1)]
    html_table(["Record", "Events", "Episodes", "Share of district-days with an event", "Average precision"],
               [[r.record, f"{r.events:,} in {r.district_days:,} district-days", str(r.episodes), pct(r.event_rate), f"{r.average_precision:.2f}"] for r in s.itertuples()])
    c = table("counts_204").query("scope == '2010-2019'").iloc[0]
    v = table("scores").query("threshold_mm == 115.6 and scope == '2010-2019' and block_weeks == 1 and model == @data.MODEL and record == 'IMD'").iloc[0]
    st.markdown(f"- Average precision should be read against the event share: a forecast with no skill scores about that share.\n"
                f"- 115.6 mm or more: {v['events']} events in {v['episodes']} episodes (IMD). Limited evidence, so it is not shown elsewhere here.\n"
                f"- 204.5 mm or more: {c['events']} events in {c['episodes']} episodes (IMD). Counts only.")

    st.subheader("Year by year, 10% target")
    years = []
    for y in PERIODS:
        one = data.target_scores(table("alert_targets"), y)
        for r in one[one["target"] == data.MAIN_TARGET].itertuples():
            years.append([y, r.record, f"{r.events:,} / {r.episodes}" + (" *" if r.episodes < data.FEW_EPISODES else ""), pct(r.miss_rate_by_episode), pct(r.false_alarm_ratio)])
    html_table(["Years", "Record", "Events / episodes", "Miss rate", FALSE_HEAD], years)
    st.caption("* Fewer than 10 episodes: not reliable. All single years rest on few episodes, so they jump around.")

    st.subheader("Misses when the records disagree")
    html_table(["Heavy rain in", "Events", "Missed", "Share missed"], [[r.event_seen_by, str(r.events), str(r.missed), pct(r.miss_rate)] for r in main_rows("misses_by_agreement").itertuples()])
    st.caption("Plain share of events, 10% target. Events seen by both records are easier to catch, partly because they are clearer and often larger.")

    st.subheader("Known limits")
    st.markdown("""- **Most alerts are false.** The 10% target is reached by alerting on more than half of season days.
- **A target is not a guarantee.** It assumes future rain episodes resemble past ones.
- A grid cell is about 28 km wide. It cannot show one hillside, a flood or a landslide.
- Gauges are sparse in the hills and change over time, so the IMD grid is an estimate.
- IMERG is mostly satellite data with a monthly gauge correction, so it is not fully independent of gauges.
- Neighbouring districts can share a grid cell, so they are not separate evidence.
- The forecast uses only 5 ensemble members and 2011 Census district borders.
- Rain days 28 September 2004 and 17 and 18 September 2006 are left out of training because forecast files are missing. No day of 2010 to 2019 is missing.
- The forecast data end in 2019. The 2024 Wayanad disaster is not included.""")


st.set_page_config(page_title="Kerala heavy rain: replay of 2010-2019", layout="wide")
pages = [st.Page(replay, title="Replay", default=True), st.Page(trade_off, title="Trade-off", url_path="trade-off"), st.Page(trust, title="Can we trust it?", url_path="trust")]
page = st.navigation(pages, position="hidden")
with st.container(horizontal=True):  # links in the page itself: the built-in menu is hidden behind a button on phones
    for one in pages:
        st.page_link(one, width="content")
st.markdown(f"**{NOTICE}**")
st.caption("Heavy rain = gridded rainfall of at least 64.5 mm in a day. Past forecasts, not live.")
try:
    page.run()
except FileNotFoundError as problem:
    st.error(f"A saved file is missing, so this page cannot be shown: {problem.filename or problem}")
