"""
Credit Approval \u2014 Streamlit front end.

Runs in either of two modes:
  API mode    calls the FastAPI service (set API_URL)
  Local mode  loads credit_model.pkl directly, no backend required

Local mode keeps the demo working if the API is asleep on a free tier, which
matters when a recruiter opens the link cold.

Run:  streamlit run streamlit_app.py
"""

import os
import requests
import streamlit as st

from common import CATEGORIES, BOUNDS, load_artifacts, predict, range_warnings

st.set_page_config(
    page_title="Credit Approval Review",
    page_icon="\u25e7",
    layout="wide",
)

API_URL = os.environ.get("API_URL", "").rstrip("/")

# ---------------------------------------------------------------- design tokens
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@600&display=swap');

:root {
  --paper:  #EEF1F4;
  --panel:  #FFFFFF;
  --ink:    #0E1621;
  --muted:  #5B6875;
  --rule:   #C3CCD6;
  --navy:   #23405E;
  --flag:   #A32E22;
  --clear:  #16624A;
  --amber:  #8A6212;
}

.stApp { background: var(--paper); }
html, body, [class*="css"] { font-family: 'IBM Plex Sans', system-ui, sans-serif; }

.masthead { border-bottom: 2px solid var(--ink); padding-bottom: 14px; margin-bottom: 6px; }
.masthead h1 {
  font-family: 'IBM Plex Serif', Georgia, serif;
  font-size: 2.05rem; font-weight: 600; color: var(--ink);
  margin: 0 0 2px 0; letter-spacing: -0.015em;
}
.masthead .sub {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--muted);
}

.legend {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--muted); border-bottom: 1px solid var(--rule);
  padding-bottom: 5px; margin: 22px 0 10px 0;
}

/* Verdict block \u2014 the one place the design raises its voice */
.verdict {
  background: var(--panel); border: 1px solid var(--rule);
  border-left: 5px solid var(--edge); padding: 22px 24px 20px 24px;
}
.verdict .tag {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.66rem; letter-spacing: 0.16em; text-transform: uppercase;
  color: var(--muted); display: block; margin-bottom: 10px;
}
.verdict .call {
  font-family: 'IBM Plex Serif', Georgia, serif;
  font-size: 1.7rem; font-weight: 600; color: var(--edge);
  line-height: 1.1; margin-bottom: 18px;
}
.verdict .figure {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 3.4rem; font-weight: 500; color: var(--ink);
  line-height: 1; letter-spacing: -0.03em;
}
.verdict .figure span { font-size: 1.4rem; color: var(--muted); }
.verdict .caption {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.68rem; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--muted); margin-top: 4px;
}

/* Risk meter with the decision threshold marked */
.meter { position: relative; height: 8px; background: #DCE2E8; margin: 20px 0 6px 0; }
.meter .fill { position: absolute; height: 100%; background: var(--edge); }
.meter .tick { position: absolute; top: -5px; width: 2px; height: 18px; background: var(--ink); }
.meter-labels {
  display: flex; justify-content: space-between;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem;
  letter-spacing: 0.08em; color: var(--muted);
}

.readout { border-top: 1px solid var(--rule); margin-top: 18px; padding-top: 12px; }
.readout div {
  display: flex; justify-content: space-between;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem;
  color: var(--muted); padding: 3px 0;
}
.readout div b { color: var(--ink); font-weight: 500; }

.notice {
  border-left: 3px solid var(--amber); background: #FBF6EA;
  padding: 10px 14px; margin-top: 14px;
  font-size: 0.8rem; color: #4A3D1E;
}

.idle {
  border: 1px dashed var(--rule); padding: 40px 24px; text-align: center;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.74rem;
  letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted);
}

.stButton > button {
  background: var(--ink); color: #fff; border: none; border-radius: 0;
  font-family: 'IBM Plex Mono', monospace; font-size: 0.76rem;
  letter-spacing: 0.14em; text-transform: uppercase;
  padding: 12px 0; width: 100%;
}
.stButton > button:hover { background: var(--navy); color: #fff; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="masthead">
      <h1>Credit Approval Review</h1>
      <div class="sub">Gradient-boosted classifier &nbsp;\u00b7&nbsp; 1,496 training applications &nbsp;\u00b7&nbsp; scored on F1</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="legend">Scoring</div>', unsafe_allow_html=True)

    threshold = st.slider(
        "Decision threshold", 0.05, 0.95, 0.50, 0.05,
        help="Applications scoring at or above this are flagged. Lower catches "
             "more rejections but raises false alarms.",
    )

    use_api = st.toggle("Use API backend", value=bool(API_URL))
    api_url = st.text_input("API URL", value=API_URL or "http://localhost:8000") if use_api else None

    st.markdown('<div class="legend">Model notes</div>', unsafe_allow_html=True)
    st.caption(
        "Trained on an 89/11 class split with balanced class weights. Recall on "
        "the rejection class plateaus near 0.40 \u2014 the model catches clear-cut "
        "rejections and misses marginal ones. Treat output as a triage signal "
        "for human review, not a decision."
    )

# ---------------------------------------------------------------- model loading
@st.cache_resource
def get_artifacts():
    return load_artifacts()


# ---------------------------------------------------------------- input form
left, right = st.columns([1.35, 1], gap="large")

with left:
    with st.form("application"):
        st.markdown('<div class="legend">Applicant</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        gender = a.selectbox("Gender", CATEGORIES["GENDER"])
        age = b.number_input("Age", 18, 100, 35, 1)
        marital = c.selectbox("Marital status", CATEGORIES["Marital_status"], index=1)

        st.markdown('<div class="legend">Employment &amp; income</div>', unsafe_allow_html=True)
        d, e = st.columns(2)
        income_type = d.selectbox("Income type", CATEGORIES["Type_Income"], index=3)
        education = e.selectbox("Education", CATEGORIES["EDUCATION"], index=1)

        employed = st.checkbox("Currently employed", value=True)
        f, g = st.columns(2)
        employed_years = f.number_input(
            "Years employed", 0.0, 60.0, 5.0, 0.5, disabled=not employed
        )
        income = g.number_input("Annual income", 0, 5_000_000, 180_000, 5_000)

        st.markdown('<div class="legend">Household</div>', unsafe_allow_html=True)
        h, i, j = st.columns(3)
        children = h.number_input("Children", 0, 20, 0, 1)
        family = i.number_input("Family members", 1, 20, 2, 1)
        housing = j.selectbox("Housing", CATEGORIES["Housing_type"], index=1)

        k, m = st.columns(2)
        car = k.selectbox("Owns a car", CATEGORIES["Car_Owner"])
        prop = m.selectbox("Owns property", CATEGORIES["Propert_Owner"], index=1)

        st.markdown('<div class="legend">Contact on file</div>', unsafe_allow_html=True)
        n, o, p = st.columns(3)
        work_phone = n.checkbox("Work phone")
        phone = o.checkbox("Phone")
        email = p.checkbox("Email")

        submitted = st.form_submit_button("Score application")

payload = {
    "GENDER": gender,
    "Car_Owner": car,
    "Propert_Owner": prop,
    "Type_Income": income_type,
    "EDUCATION": education,
    "Marital_status": marital,
    "Housing_type": housing,
    "age_years": float(age),
    "employed_years": float(employed_years),
    "currently_employed": bool(employed),
    "Annual_income": float(income),
    "CHILDREN": int(children),
    "Family_Members": int(family),
    "Work_Phone": int(work_phone),
    "Phone": int(phone),
    "EMAIL_ID": int(email),
}


def score(payload, threshold):
    """Route to the API when enabled, otherwise score in-process."""
    if use_api and api_url:
        response = requests.post(
            f"{api_url.rstrip('/')}/predict",
            json=payload,
            params={"threshold": threshold},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    result = predict(payload, get_artifacts(), threshold=threshold)
    result["warnings"] = range_warnings(payload)
    return result


# ---------------------------------------------------------------- verdict panel
with right:
    st.markdown('<div class="legend">Decision</div>', unsafe_allow_html=True)

    if not submitted:
        st.markdown(
            '<div class="idle">Complete the form and score an application</div>',
            unsafe_allow_html=True,
        )
    else:
        try:
            with st.spinner("Scoring\u2026"):
                result = score(payload, threshold)
        except requests.exceptions.RequestException as exc:
            st.error(
                f"Could not reach the API at {api_url}. On a free tier the first "
                f"request after inactivity can take up to a minute while the "
                f"service wakes.\n\n`{exc}`"
            )
            st.stop()
        except Exception as exc:
            st.error(f"Scoring failed: {exc}")
            st.stop()

        probability = result["rejection_probability"]
        flagged = result["prediction"] == 1
        edge = "var(--flag)" if flagged else "var(--clear)"

        st.markdown(
            f"""
            <div class="verdict" style="--edge: {edge};">
              <span class="tag">Model output</span>
              <div class="call">{result['verdict']}</div>
              <div class="figure">{probability * 100:.1f}<span>%</span></div>
              <div class="caption">Probability of rejection</div>

              <div class="meter">
                <div class="fill" style="width: {probability * 100:.1f}%;"></div>
                <div class="tick" style="left: {threshold * 100:.1f}%;"></div>
              </div>
              <div class="meter-labels"><span>0%</span>
                <span>threshold {threshold:.0%}</span><span>100%</span></div>

              <div class="readout">
                <div><span>Class</span><b>{result['prediction']} \u2014 {'rejected' if flagged else 'approved'}</b></div>
                <div><span>Confidence</span><b>{result['confidence']}</b></div>
                <div><span>Scored via</span><b>{'API' if use_api else 'local model'}</b></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for warning in result.get("warnings", []):
            st.markdown(f'<div class="notice">{warning}</div>', unsafe_allow_html=True)

        if result["confidence"] == "low":
            st.markdown(
                '<div class="notice">Score sits near the decision boundary. '
                'Route to manual review.</div>',
                unsafe_allow_html=True,
            )
