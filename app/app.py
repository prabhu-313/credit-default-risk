"""Credit decision demo: score a sample holdout applicant with the frozen model.

Run from the project root:  python -m streamlit run app/app.py

Every score comes from CreditScorer, the same class the notebook used for the
holdout run, so the app and the notebook give the same number for the same row.
The cost sliders only show what other assumptions would imply; the deployed
decision always uses the frozen cutoff.
"""

import sys
from pathlib import Path

import streamlit as st

# Streamlit runs this file as a script, so make the project root importable for src.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import breakeven_cutoff  # noqa: E402
from src.scoring import APPROVE, CreditScorer, apply_edits, load_scoring_examples  # noqa: E402

FROZEN_MARGIN, FROZEN_LOSS = 0.10, 0.60


@st.cache_resource
def load_scorer():
    return CreditScorer.load()


@st.cache_data
def load_examples():
    return load_scoring_examples()


def expected_profit(probability, credit, margin, loss):
    """Expected profit of approving one loan: earn m x credit if repaid, lose L x credit if not."""
    return (1 - probability) * margin * credit - probability * loss * credit


st.set_page_config(page_title="Credit decision demo", layout="centered")
st.title("Credit decision demo")
st.info("A demonstration on public Kaggle data (Home Credit Default Risk). "
        "It is a learning project, not a lending tool, and must not be used to decide on real applications.")

scorer = load_scorer()
rows, expected = load_examples()

# Applicant choice and edits
applicant = st.selectbox("Sample holdout applicant", rows.index,
                         format_func=lambda i: f"{i} (scored {expected.loc[i, 'decision']} in the holdout run)")
original = rows.loc[[applicant]]
left, right = st.columns(2)
income = left.number_input("Annual income", min_value=0.0, step=5_000.0,
                           value=float(original["AMT_INCOME_TOTAL"].iloc[0]))
credit = right.number_input("Credit amount", min_value=1.0, step=10_000.0,
                            value=float(original["AMT_CREDIT"].iloc[0]))
row = apply_edits(original, income, credit)
st.caption("Changing the amounts recomputes credit to income, annuity to income, credit to goods price "
           "and annuity to credit. The annuity moves with the credit amount (same term and rate); "
           "the goods price stays as it was.")

# Score through the frozen scorer only
result = scorer.score(row).iloc[0]
probability = float(result["probability"])

st.subheader("Result")
first, second = st.columns(2)
first.metric("Probability of default (calibrated)", f"{probability:.1%}")
second.metric(f"Decision at the frozen cutoff {scorer.cutoff:.1%}", result["decision"].capitalize())

reasons = [result[f"reason_{rank}"] for rank in (1, 2, 3) if result[f"reason_{rank}"] is not None]
if result["decision"] == APPROVE:
    st.write("No decline reasons: the applicant is approved.")
else:
    st.write("Main reasons the risk is above the cutoff:")
    st.markdown("\n".join(f"{rank}. {reason}" for rank, reason in enumerate(reasons, start=1)))

edited = income != original["AMT_INCOME_TOTAL"].iloc[0] or credit != original["AMT_CREDIT"].iloc[0]
if not edited:
    # Unedited rows must give exactly the probability saved by the holdout run.
    same = probability == expected.loc[applicant, "probability"]
    st.caption("Same probability as the saved holdout run." if same
               else "Warning: this differs from the saved holdout probability.")

# What-if costs, never used for the decision above
with st.sidebar:
    st.header("What if the costs were different?")
    margin = st.slider("Margin m (share of credit earned on a repaid loan)", 0.01, 0.30, FROZEN_MARGIN, 0.01)
    loss = st.slider("Loss rate L (share of credit lost on a default)", 0.10, 1.00, FROZEN_LOSS, 0.05)
    cutoff = breakeven_cutoff(margin, loss)
    st.metric("Implied cutoff m / (m + L)", f"{cutoff:.1%}")
    st.metric("Expected profit of approving this loan", f"{expected_profit(probability, credit, margin, loss):,.0f}")
    st.write(f"At this cutoff the applicant would be: **{'approved' if probability < cutoff else 'rejected'}**.")
    st.caption(f"What-if only. The deployed decision uses the frozen cutoff {scorer.cutoff:.4f}, "
               f"set from m = {FROZEN_MARGIN:.2f} and L = {FROZEN_LOSS:.2f} before the holdout run.")
