# [AI-GENERATED]
"""Shared look: page styling, the rating panel, the score statement and chart defaults."""
from html import escape

import plotly.graph_objects as go
import streamlit as st

APP_NAME = "Basis"                        # change the app's name here
REPO_URL = ""                             # paste your GitHub link here to show it on the Method page

PANEL, LINE, TEXT, MUTED = "#172131", "#2a374d", "#e8edf5", "#93a1b8"
AMBER, UP, DOWN = "#f0a830", "#35bd90", "#f26d78"
STOCK, INDEX = "#d28e05", "#338ced"       # chart lines: this stock, S&P 500 (checked for colour blindness)
RATING_COLOR = {"BUY": UP, "SELL": DOWN, "HOLD": TEXT, "NOT RATED": MUTED}
RATING_ICON = {"BUY": "▲", "SELL": "▼", "HOLD": "■", "NOT RATED": "–"}

CSS = f"""<style>
.block-container {{ max-width: 1180px; padding-top: 4.5rem; padding-bottom: 4rem; }}
#MainMenu, footer {{ visibility: hidden; }}
.num {{ font-variant-numeric: tabular-nums; }}
.mut {{ color: {MUTED}; }}
.head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 8px 32px; margin: 4px 0 2px; }}
.head h1 {{ font-size: 2.1rem; line-height: 1.15; font-weight: 600; letter-spacing: -.02em; margin: 0; padding: 0; }}
.head .price {{ font-size: 2.1rem; line-height: 1.15; font-weight: 500; letter-spacing: -.02em; }}
.tick {{ font-family: GeistMono, monospace; color: {AMBER}; }}
.verdict {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; margin-top: 14px; }}
.verdict .cols {{ display: grid; grid-template-columns: 1fr 1fr; }}
.verdict .side {{ padding: 22px 26px 24px; }}
.verdict .side + .side {{ border-left: 1px solid {LINE}; }}
.verdict .q {{ color: {MUTED}; font-size: .95rem; }}
.verdict .big {{ font-size: 2.6rem; font-weight: 650; letter-spacing: -.02em; line-height: 1.2; margin: 2px 0 14px; }}
.verdict .big i {{ font-style: normal; font-size: 1.3rem; vertical-align: .35em; margin-right: 10px; }}
.verdict .sum {{ border-top: 1px solid {LINE}; padding: 15px 26px; font-size: 1.05rem; }}
.track {{ position: relative; height: 8px; border-radius: 4px; background: {LINE}; margin: 6px 0 8px; }}
.track .zone {{ position: absolute; top: 0; bottom: 0; }}
.track .pin {{ position: absolute; top: -5px; width: 4px; height: 18px; border-radius: 2px; background: {TEXT}; box-shadow: 0 0 0 3px {PANEL}; transform: translateX(-2px); }}
.scale {{ display: flex; justify-content: space-between; color: {MUTED}; font-size: .82rem; }}
.pair {{ display: flex; justify-content: space-between; gap: 16px; padding: 5px 0; }}
.stmt {{ width: 100%; border-collapse: collapse; }}
.stmt td, .stmt th {{ padding: 9px 0 9px 12px; text-align: right; border: 0; font-weight: 400; }}
.stmt td:first-child, .stmt th:first-child {{ text-align: left; padding-left: 0; }}
.stmt th {{ color: {MUTED}; font-size: .85rem; padding-bottom: 4px; }}
.stmt tbody tr + tr td {{ border-top: 1px solid {LINE}; }}
.stmt tr.total td {{ border-top: 1px solid {TEXT}; font-weight: 600; font-size: 1.1rem; }}
.stmt tr.total td:last-child span {{ border-bottom: 4px double {TEXT}; padding-bottom: 3px; }}
.stmt .bar {{ width: 34%; }}
.bar div {{ height: 6px; border-radius: 3px; background: {LINE}; position: relative; }}
.bar div b {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 3px; background: {AMBER}; }}
[data-tag], [data-tag] *, [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] p {{ color: #0f1622 !important; font-weight: 550; }}
.news {{ display: grid; grid-template-columns: 92px 1fr; gap: 2px 16px; padding: 12px 0; border-top: 1px solid {LINE}; }}
.news a {{ color: {TEXT}; text-decoration: none; }} .news a:hover {{ text-decoration: underline; }}
@media (max-width: 720px) {{
  .verdict .cols {{ grid-template-columns: 1fr; }}
  .verdict .side + .side {{ border-left: 0; border-top: 1px solid {LINE}; }}
  .verdict .side, .verdict .sum {{ padding-left: 18px; padding-right: 18px; }}
  .head h1, .head .price {{ font-size: 1.6rem; }}
  .stmt .bar {{ display: none; }}
}}
</style>"""


def header(result):
    record, change = result["record"], result["change"]
    color, arrow = (UP, "▲") if change >= 0 else (DOWN, "▼")
    place = ", ".join(escape(str(x)) for x in (record.get("industry"), record.get("sector")) if x)
    st.html(f"""<div class="head"><div><h1>{escape(result['name'])}</h1>
      <div class="mut"><span class="tick">{escape(result['ticker'])}</span>&ensp;{place}</div></div>
      <div class="num"><div class="price">${result['price']:,.2f}</div>
      <div style="color:{color}">{arrow} {abs(change):.2%} <span class="mut">last trading day</span></div></div></div>""")


def rating_text(rating, size=""):
    return f'<span style="color:{RATING_COLOR[rating]};{size}">{RATING_ICON[rating]} {rating}</span>'


def verdict(result, summary, buy, sell, drop_rate):
    """The two ratings side by side, with one plain sentence underneath."""
    relative, alone = result["relative"], result["standalone"]
    if relative["score"] is None:
        track = '<div class="mut">Too few company numbers were available to score this stock fairly.</div>'
    else:
        track = f"""<div class="track"><div class="zone" style="left:0;width:{sell}%;background:{DOWN}55;border-radius:4px 0 0 4px"></div>
          <div class="zone" style="left:{buy}%;right:0;background:{UP}55;border-radius:0 4px 4px 0"></div>
          <div class="pin" style="left:{relative['score']:.0f}%"></div></div>
          <div class="scale"><span>Sell</span><span class="num" style="color:{TEXT}">Score {relative['score']:.0f} of 100</span><span>Buy</span></div>"""

    def big(rating):
        return f'<div class="big" style="color:{RATING_COLOR[rating]}"><i>{RATING_ICON[rating]}</i>{rating.capitalize()}</div>'

    st.html(f"""<div class="verdict"><div class="cols">
      <div class="side"><div class="q">Will it beat the S&amp;P 500?</div>{big(relative['rating'])}{track}</div>
      <div class="side"><div class="q">Is the reward worth the risk?</div>{big(alone)}
        <div class="pair"><span class="mut">Chance of beating cash over 12 months</span><span class="num">{result['beat_cash']:.0%}</span></div>
        <div class="pair"><span class="mut">Chance of a 20% drop along the way</span><span class="num">{result['drop_chance']:.0%}
          <span class="mut">(typical {drop_rate:.0%})</span></span></div></div>
      </div><div class="sum">{escape(summary)}</div></div>""")


def statement(relative):
    """The score laid out like a financial statement: every line adds up to the total."""
    rows = ""
    for line in relative["lines"]:
        has = line["score"] is not None
        note = "" if line["weight"] else ' <span class="mut">(not counted)</span>'
        bar = f'<b style="width:{line["score"]:.0f}%;{"" if line["weight"] else "background:" + MUTED}"></b>' if has else ""
        rows += f"""<tr><td>{escape(line['name'])}{note}</td><td class="bar"><div>{bar}</div></td>
          <td class="num">{f"{line['score']:.0f}" if has else "n/a"}</td><td class="num">{line['weight']:.0f}%</td>
          <td class="num">{line['points']:.1f}</td></tr>"""
    st.html(f"""<table class="stmt"><thead><tr><th>Pillar</th><th class="bar"></th><th>Score</th><th>Weight</th><th>Points</th></tr></thead>
      <tbody>{rows}<tr class="total"><td>Total score</td><td class="bar"></td><td></td><td class="num">100%</td>
      <td class="num"><span>{relative['score']:.1f}</span></td></tr></tbody></table>""")


def competitor_table(details):
    """Each measure next to the middle value of its competitors."""
    def show(key, value):
        return "n/a" if value is None else f"{-value:.0f}%" if key == "low_debt" else f"{value:.1%}"
    rows = "".join(f"""<tr><td>{escape("Debt to equity" if d["key"] == "low_debt" else d["label"])}</td>
      <td class="num">{show(d["key"], d["value"])}</td><td class="num mut">{show(d["key"], d["peer_median"])}</td>
      <td class="num">{"n/a" if d["score"] is None else f"{d['score']:.0f}"}</td></tr>""" for d in details)
    st.html(f"""<table class="stmt"><thead><tr><th>Measure</th><th>This company</th><th>Typical rival</th><th>Score</th></tr></thead>
      <tbody>{rows}</tbody></table>""")


def chart(fig, height=360, **layout):
    """Same quiet style for every chart."""
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=16, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Geist, sans-serif", size=13, color=MUTED),
                      hoverlabel=dict(bgcolor="#1c2738", bordercolor=LINE, font=dict(color=TEXT)),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=TEXT)))
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor=LINE, zeroline=False, showgrid=False, linecolor=LINE, automargin=True, title_font_size=13)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, automargin=True, title_font_size=13)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def new_figure():
    return go.Figure()


def disclaimer():
    st.caption("For learning, not investment advice. No model can reliably predict stock prices.")
