"""Procurement Controls Monitor: a priced review queue for public procurement (Greek open data).

Dashboard layout: top bar, tab strip, bordered panels with big numbers, sparklines and bars.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RES = Path(__file__).resolve().parents[1] / "results"
S = json.loads((RES / "summary.json").read_text())
Q = pd.read_csv(RES / "review_queue.csv", dtype={"cpv_div": str})
H = pd.read_csv(RES / "award_histogram.csv")
B = pd.read_csv(RES / "bunching_by_buyer.csv")
P = pd.read_csv(RES / "power_by_buyer_size_30k.csv")

# ------------------------------------------------------------------ palette
PAGE, PANEL, EDGE = "#2A2144", "#1B1230", "#3B2F5E"
TITLE, INK, MUTE = "#9C8BD1", "#F2EEFF", "#8F84B5"
MINT, VIOLET, MAGENTA, SALMON, CREAM = "#3DFFD3", "#5B2A86", "#C23FA3", "#F4A58A", "#F7DD9A"
TYPE_COL = {"split": MINT, "duplicate": VIOLET, "overpay": MAGENTA, "bunching": SALMON}
LABELS = {"split": "Possible split orders", "duplicate": "Identical duplicate payments",
          "overpay": "Payments above contract value", "bunching": "Buyer bunching under a limit"}
CPV = {"03": "Agriculture", "09": "Petroleum, energy", "15": "Food, beverages", "18": "Clothing", "22": "Printed matter",
       "30": "Office equipment", "31": "Electrical machinery", "32": "Telecom equipment", "33": "Medical equipment",
       "34": "Transport equipment", "35": "Security equipment", "38": "Lab equipment", "39": "Furniture",
       "42": "Industrial machinery", "44": "Construction structures", "45": "Construction works",
       "48": "Software", "50": "Repair, maintenance", "51": "Installation services", "55": "Hotel, catering",
       "60": "Transport services", "63": "Transport support", "64": "Post, telecom", "65": "Utilities",
       "66": "Financial services", "70": "Real estate", "71": "Architecture, engineering", "72": "IT services",
       "73": "Research", "75": "Public administration", "77": "Agriculture services", "79": "Business services",
       "80": "Education", "85": "Health, social", "90": "Sewage, refuse", "92": "Recreation", "98": "Other services"}

st.set_page_config(page_title="Procurement Controls Monitor", layout="wide")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito+Sans:wght@300;400;600;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family:'Nunito Sans',sans-serif; }}
.stApp {{ background:{PAGE}; }}
header[data-testid="stHeader"] {{ display:none; }} footer, #MainMenu {{ visibility:hidden; }}
.block-container {{ max-width:100%; padding:0 1.1rem 2rem 1.1rem; }}
/* top bar */
.topbar {{ margin:0 -1.1rem; background:#262626; border-bottom:2px solid #38D9C0; height:62px; display:flex; align-items:center; padding:0 1.6rem; gap:2.2rem; }}
.brand {{ color:#fff; font-size:23px; font-weight:300; letter-spacing:.3px; display:flex; align-items:center; gap:9px; }}
.brand i {{ width:20px; height:20px; display:inline-block; background:linear-gradient(135deg,{MINT} 0 50%,#8F6CF0 50% 100%); border-radius:4px; }}
.brand b {{ font-weight:700; }}
.navitem {{ color:#fff; font-size:14px; font-weight:600; letter-spacing:.6px; text-transform:uppercase; }}
.navitem.on {{ border-bottom:2px solid {MINT}; padding-bottom:3px; }}
.topright {{ margin-left:auto; color:#9a9a9a; font-size:12px; display:flex; gap:1.6rem; }}
/* tab strip */
div[data-baseweb="tab-list"], div[role="tablist"], .stTabs [role="tablist"] {{ margin:0 -1.1rem; padding:0 1.6rem; background:#F3F1F8; gap:2.6rem; height:50px; border-bottom:1px solid #DAD5EA; }}
[role="tab"] {{ background:transparent !important; height:50px; padding:0 .2rem; }}
[role="tab"] p {{ color:#8A86A0 !important; font-size:14px; font-weight:600; letter-spacing:.2px; }}
[role="tab"][aria-selected="true"] p {{ color:#2B2640 !important; }}
div[data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-highlight"] {{ background:linear-gradient(90deg,#38D9C0,#6C5CE7); height:3px; }}
div[data-baseweb="tab-border"] {{ display:none; }}
/* panels */
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:{PANEL}; border:1px solid {EDGE}; border-radius:3px; }}
.ptitle {{ color:{TITLE}; font-size:14px; letter-spacing:.7px; text-transform:uppercase; font-weight:400; margin-bottom:.2rem; }}
.big {{ color:{MINT}; font-size:42px; font-weight:300; line-height:1.1; text-align:center; letter-spacing:.5px; }}
.big.sm {{ font-size:34px; }}
.biglab {{ color:{INK}; font-size:12px; font-weight:600; letter-spacing:.8px; text-transform:uppercase; text-align:center; margin-top:2px; }}
.strip {{ display:flex; justify-content:space-around; background:#241A3D; border-radius:3px; padding:7px 4px; margin:.5rem 0 .6rem; font-size:11.5px; color:{TITLE}; letter-spacing:.5px; text-transform:uppercase; }}
.strip b {{ color:{MINT}; font-weight:600; margin-left:5px; }}
.lgd {{ display:flex; align-items:center; gap:12px; padding:7px 0; color:{INK}; font-size:13px; letter-spacing:.4px; text-transform:uppercase; }}
.lgd .sw {{ width:12px; height:12px; display:inline-block; }}
.lgd .n {{ margin-left:auto; color:{INK}; font-weight:600; }}
.cpvrow {{ display:flex; flex-direction:column; align-items:center; margin:.55rem 0; }}
.note {{ background:#241A3D; border-left:3px solid {SALMON}; padding:10px 14px; color:{INK}; font-size:13.5px; line-height:1.55; border-radius:2px; margin-top:.6rem; }}
p, li, label, .stMarkdown, [data-testid="stCaptionContainer"] {{ color:{INK}; }}
[data-testid="stCaptionContainer"] {{ color:{MUTE}; }}
[data-testid="stMetricValue"] {{ color:{MINT}; font-weight:300; }} [data-testid="stMetricLabel"] p {{ color:{TITLE}; text-transform:uppercase; letter-spacing:.6px; font-size:12px; }}
</style>""", unsafe_allow_html=True)


def fmt(x):
    return f"{x/1e6:,.1f}M" if x >= 1e6 else f"{x/1e3:,.0f}k"


def base(fig, h):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, family="Nunito Sans"),
                      margin=dict(l=4, r=4, t=6, b=4), showlegend=False)
    return fig


def spark(y, color=MINT, h=62, dotted=True):
    fig = go.Figure(go.Scatter(y=y, mode="lines", line=dict(color=color, width=1.6, dash="dot" if dotted else "solid", shape="spline")))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return base(fig, h)


def minibars(x, y, color=MINT, h=118):
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=color))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(bargap=.35)
    return base(fig, h)


def axes(fig):
    fig.update_xaxes(gridcolor=EDGE, zerolinecolor=EDGE, color=MUTE)
    fig.update_yaxes(gridcolor=EDGE, zerolinecolor=EDGE, color=MUTE)
    return fig


CFG = {"displayModeBar": False}

# ------------------------------------------------------------------ derived numbers
n_tests = sum(S["buyers_in_range"].values())
n_flag = sum(S["buyers_flagged_q05"].values())
by_type = Q.groupby("type").agg(n=("lead_id", "size"), exp=("exposure_capped", "sum")).reindex(["split", "duplicate", "overpay", "bunching"])
total_exp = Q["exposure_capped"].sum()
h30 = H[H["threshold"] == 30000]

# ------------------------------------------------------------------ top bar
st.markdown("""<div class="topbar">
<div class="brand"><i></i><span>controls<b>monitor</b></span></div>
<span class="navitem on">Dashboard</span>
<div class="topright"><span>Greek public procurement &middot; snapshot 2026-10-07</span><span>Source: Diavgis, CC-BY 4.0</span><span>Leads for a human reviewer, never findings</span></div>
</div>""", unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs(["Overview", "Buyers", "Review queue", "Validation & limits"])

# ================================================================== OVERVIEW
with t1:
    st.write("")
    c1, c2 = st.columns([1, 1.05], gap="small")
    with c1.container(border=True):
        st.markdown('<div class="ptitle">Quick stats</div>', unsafe_allow_html=True)
        a, b = st.columns([1, 1.5])
        a.markdown(f'<div class="big">{S["queue_leads"]:,}</div><div class="biglab">Leads in queue</div>', unsafe_allow_html=True)
        b.plotly_chart(spark(h30["awards"].tolist()), width="stretch", config=CFG)
        st.markdown(f'<div class="strip"><span>Split<b>{by_type.loc["split","n"]:,}</b></span><span>Duplicate<b>{by_type.loc["duplicate","n"]:,}</b></span>'
                    f'<span>Overpay<b>{by_type.loc["overpay","n"]:,}</b></span><span>Bunching<b>{by_type.loc["bunching","n"]:,}</b></span></div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        a.markdown(f'<div class="big sm">{n_flag} / {n_tests}</div><div class="biglab">Buyers flagged</div>', unsafe_allow_html=True)
        a.plotly_chart(minibars(["30k", "60k"], [S["buyers_flagged_q05"]["30000"], S["buyers_flagged_q05"]["60000"]]), width="stretch", config=CFG)
        b.markdown(f'<div class="big sm">{S["double_payment_chains"]}</div><div class="biglab">Double-payment contracts</div>', unsafe_allow_html=True)
        ov = np.log10(Q.loc[Q.type == "overpay", "exposure_capped"].clip(lower=1))
        b.plotly_chart(minibars(list(range(12)), np.histogram(ov, bins=12)[0]), width="stretch", config=CFG)
    with c2.container(border=True):
        st.markdown('<div class="ptitle">Exposure by lead type</div>', unsafe_allow_html=True)
        a, b = st.columns([1.1, 1])
        share = by_type["exp"] / by_type["exp"].sum()
        pie_text = [f"{v:.0%}" if v > 0.05 else "" for v in share]
        pie = go.Figure(go.Pie(labels=[LABELS[k] for k in by_type.index], values=by_type["exp"], hole=0, sort=False,
                               marker=dict(colors=[TYPE_COL[k] for k in by_type.index], line=dict(color=PANEL, width=1)),
                               text=pie_text, textinfo="text",
                               textfont=dict(color="#FFFFFF", size=12), direction="clockwise"))
        pie.update_layout(uniformtext_minsize=11, uniformtext_mode="hide")
        a.plotly_chart(base(pie, 300), width="stretch", config=CFG)
        with b:
            for k in by_type.index:
                hist = np.histogram(np.log10(Q.loc[Q.type == k, "exposure_capped"].clip(lower=1)), bins=14)[0]
                l, r = st.columns([1.5, 1])
                l.markdown(f'<div class="lgd"><span class="sw" style="background:{TYPE_COL[k]}"></span>{k}<span class="n">{int(by_type.loc[k, "n"]):,}</span></div>', unsafe_allow_html=True)
                r.plotly_chart(spark(hist.tolist(), TYPE_COL[k] if k != "duplicate" else "#9B6BD6", h=40, dotted=False), width="stretch", config=CFG)
        st.caption(f"EUR {total_exp/1e6:,.0f}M total exposure if every lead were real. Not a loss estimate; single leads are capped at EUR 1M.")
    d1, d2 = st.columns([1, 1.05], gap="small")
    with d1.container(border=True):
        st.markdown('<div class="ptitle">Exposure by procurement category (CPV division)</div>', unsafe_allow_html=True)
        cp = Q.dropna(subset=["cpv_div"]).copy()
        cp["cpv_div"] = cp["cpv_div"].str.replace(".0", "", regex=False).str.zfill(2)
        top = cp.groupby("cpv_div")["exposure_capped"].agg(["sum", "size"]).sort_values("sum", ascending=False).head(6)
        a, b = st.columns([1, 1.7])
        with a:
            for code, row in top.head(3).iterrows():
                st.markdown(f'<div class="cpvrow"><div class="big sm">{fmt(row["sum"])}</div><div class="biglab">{CPV.get(code, "CPV " + code)}</div></div>', unsafe_allow_html=True)
        fig = go.Figure(go.Bar(y=[CPV.get(c, "CPV " + c) for c in top.index][::-1], x=top["sum"][::-1], orientation="h",
                               marker_color=[MINT, MINT, MINT, "#7E6BB5", "#7E6BB5", "#7E6BB5"][::-1]))
        fig.update_layout(bargap=.3)
        b.plotly_chart(axes(base(fig, 250)), width="stretch", config=CFG)
        st.caption("Leads with a CPV code only (about 63% of leads). Bunching leads carry none.")
    with d2.container(border=True):
        st.markdown('<div class="ptitle">The limit creates a cliff</div>', unsafe_allow_html=True)
        T = st.radio("Legal limit (net of VAT)", [30000, 60000], horizontal=True, format_func=lambda x: f"EUR {x:,}", label_visibility="collapsed")
        h = H[H["threshold"] == T]
        mid = (h["lo"] + h["hi"]) / 2
        fig = go.Figure(go.Bar(x=mid, y=h["awards"], marker_color=[MINT if m <= T else VIOLET for m in mid]))
        fig.add_vline(x=T, line_color=CREAM, line_dash="dash")
        fig.update_layout(bargap=.15, xaxis_title="Award value, EUR net", yaxis_title="Awards")
        st.plotly_chart(axes(base(fig, 250)), width="stretch", config=CFG)
        st.caption("Awards just under a direct-award limit are normal. The useful question is who bunches more than comparable buyers.")
    st.markdown('<div class="note">Every lead is a question for a reviewer, not an accusation. Buyers and suppliers are salted hash labels and no tax IDs appear anywhere. The dataset has no fraud labels.</div>', unsafe_allow_html=True)

# ================================================================== BUYERS
with t2:
    st.write("")
    with st.container(border=True):
        st.markdown('<div class="ptitle">Which buyers bunch more than their peers?</div>', unsafe_allow_html=True)
        Tb = st.radio("Limit", [30000, 60000], horizontal=True, format_func=lambda x: f"EUR {x:,}", key="tb")
        b = B[B["threshold"] == Tb].copy()
        b["flagged"] = b["q_value"] < 0.05
        fig = go.Figure()
        for flag, col, name in ((False, "#7E6BB5", "Within normal spread"), (True, MINT, "Flagged (q < 0.05)")):
            s = b[b["flagged"] == flag]
            fig.add_trace(go.Scatter(x=s["n"], y=s["excess"], mode="markers", name=name, marker=dict(color=col, size=10, opacity=.9), text=s["buyer"],
                                     hovertemplate="%{text}<br>awards in range %{x}<br>extra just-under awards %{y:.1f}<extra></extra>"))
        fig.update_layout(xaxis_title="Awards in range (0.5 x limit to limit)", yaxis_title="Extra just-under awards vs peers", xaxis_type="log")
        axes(base(fig, 360))
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch", config=CFG)
        st.dataframe(b.sort_values("q_value").head(8)[["buyer", "n", "near", "expected", "excess", "z_raw", "z", "q_value"]].round(3), hide_index=True, width="stretch")
        st.caption("z_raw is the plain binomial score against peers; z is after an empirical-null correction because buyers differ legitimately. At EUR 30,000 the raw test flags 43 buyers; the corrected test flags 2.")

# ================================================================== REVIEW QUEUE
with t3:
    st.write("")
    with st.container(border=True):
        st.markdown('<div class="ptitle">The priced review queue: change the assumptions</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        cost = c1.slider("Review cost per lead (EUR)", 50, 2000, 300, 50)
        rec = c2.slider("Share of exposure recoverable if real", 0.1, 1.0, 0.5, 0.05)
        cap = c3.slider("Cap on exposure per lead (EUR)", 50_000, 5_000_000, 1_000_000, 50_000)
        st.caption("Assumed hit rate by lead type (share of reviewed leads that turn out real). These are inputs, not results.")
        cols = st.columns(4)
        hit = {k: cols[i].slider(LABELS[k], 0.01, 0.9, d, 0.01) for i, (k, d) in enumerate({"bunching": .10, "split": .05, "overpay": .25, "duplicate": .10}.items())}
        x = Q.copy()
        x["exposure_capped"] = x["exposure"].clip(upper=cap)
        x["hit_rate"] = x["type"].map(hit)
        x["expected_value"] = x["hit_rate"] * rec * x["exposure_capped"] - cost
        x["breakeven_hit_rate"] = cost / (x["exposure_capped"] * rec)
        x = x.sort_values("expected_value", ascending=False)
        pos = int((x["expected_value"] > 0).sum())
        cA, cB, cC = st.columns(3)
        cA.metric("Leads worth reviewing", f"{pos:,} of {len(x):,}")
        cB.metric("Expected net value", f"EUR {x.loc[x['expected_value'] > 0, 'expected_value'].sum():,.0f}")
        cC.metric("Review budget needed", f"EUR {pos * cost:,.0f}")
        types = st.multiselect("Lead types", list(LABELS), default=list(LABELS), format_func=LABELS.get)
        view = x[x["type"].isin(types)].head(25).copy()
        view["type"] = view["type"].map(LABELS)
        view["breakeven_hit_rate"] = (view["breakeven_hit_rate"] * 100).round(1).astype(str) + "%"
        st.dataframe(view[["lead_id", "type", "buyer", "supplier", "cpv_div", "exposure", "breakeven_hit_rate", "expected_value", "detail"]].round(0), hide_index=True, width="stretch")
        st.caption("Break-even hit rate = review cost / (exposure x recoverable share): how often a lead like this must be real for the review to pay. It needs no assumed probability. Expected value uses the hit rates above.")

# ================================================================== VALIDATION & LIMITS
with t4:
    st.write("")
    v1, v2 = st.columns([1, 1], gap="small")
    with v1.container(border=True):
        st.markdown('<div class="ptitle">Can the bunching test see a planted problem?</div>', unsafe_allow_html=True)
        fig = go.Figure()
        for share, col in ((0.6, SALMON), (1.0, MINT)):
            p = P[P["share_of_sublimit_awards_moved"] == share]
            fig.add_trace(go.Bar(x=p["buyer_size"].astype(str), y=p["recall"] * 100, name=f"{int(share*100)}% moved", marker_color=col, text=(p["recall"] * 100).round(0), texttemplate="%{text:.0f}%", textposition="outside", textfont=dict(color=INK, size=12)))
        fig.update_layout(barmode="group", xaxis_title="Buyer size (awards in range)", yaxis_title="Planted buyers detected, %")
        axes(base(fig, 330))
        fig.update_layout(showlegend=True, legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", font=dict(size=12)),
                          margin=dict(l=4, r=4, t=40, b=4), yaxis_range=[0, 118])
        st.plotly_chart(fig, width="stretch", config=CFG)
        st.caption("Legend: share of a buyer's sub-limit awards moved to just under the limit. Anomalies planted in a copy of the real data (20 buyers x 8 repeats per strength). This tests the test's power, not real fraud detection. A typical buyer has 46 awards in range, so only extreme patterns or big buyers stand out.")
    with v2.container(border=True):
        st.markdown('<div class="ptitle">What this does not show</div>', unsafe_allow_html=True)
        st.markdown("""
- **No ground truth.** No fraud labels exist. Planted anomalies show the machinery works, not that real cases are caught.
- **Seven months only** (2026-03-01 to 2026-10-07). Contracts are often unfinished, so under-payment is never flagged.
- **VAT.** Limits are tested on KIMDIS net amounts only (about 82% of Diavgeia amounts silently include VAT). Payments are compared with contract gross value.
- **Absurd ratios** (payment above 10x the contract) are treated as source typos and kept out of the queue.
- **Framework agreements and repeat deliveries** look like split orders and duplicate payments. Leads, not findings.
- **Hit rates and review cost are assumptions**, adjustable on the Review queue tab.
- Source: Diavgis Greek public procurement dataset (CC-BY 4.0), https://diavgis.gr. Natural persons are pseudonymised in the source and never re-identified here.
""")
