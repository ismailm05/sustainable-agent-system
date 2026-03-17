import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import streamlit as st
import pandas as pd

from orchestrator.orchestrator import run_pipeline

# Configure Streamlit page
st.set_page_config(page_title="Intelligent Recommendation System", layout="centered")

st.title("Intelligent Recommendation System")

st.markdown(
    """
    Select a user profile and a context to generate a sustainability recommendation. 
    The system will calculate your estimated carbon footprint, retrieve relevant knowledge,
    generate a recommendation, check for ethical compliance, and provide an explanation
    and motivational message. You can explore the raw data returned by the pipeline
    in the table below.
    """
)

# Available profiles and contexts
profiles = [
    "student",
    "urban_student",
    "disabled_user",
    "energy_saver",
    "streaming_user",
    "rural_student",
    "city_professional",
    "senior_citizen",
    "suburban_family",
    "eco_warrior",
    "technology_professional",
    "commuter",
    "rural_farmer",
    "digital_nomad",
    "energy_hog"
]

contexts = ["mobility", "energy", "digital"]

# User input widgets
profile_id = st.selectbox("Choose a profile", profiles)
context = st.selectbox("Choose a context", contexts)

if st.button("Generate recommendation"):
    # Run the orchestrator pipeline
    result = run_pipeline(profile_id, context)
    rec = result["recommendation"]
    # Display recommendation and details
    st.subheader("Recommendation")
    st.write(rec["recommendation"])

    st.subheader("Reasoning")
    st.write(rec["reasoning"])

    st.subheader("Expected Environmental Benefit")
    st.write(rec["expected_environmental_benefit"])

    st.subheader("Sustainability Score")
    st.write(f"{rec['sustainability_score']:.2f}")

    st.subheader("Confidence Score")
    st.write(f"{rec['confidence_score']:.2f}")

    # Show footprint analysis
    st.subheader("Footprint Analysis (arbitrary units)")
    footprint = result["footprint"]
    footprint_df = pd.DataFrame([
        {
            "Category": "Transport",
            "Value": footprint["transport"]
        },
        {
            "Category": "Energy",
            "Value": footprint["energy"]
        },
        {
            "Category": "Digital",
            "Value": footprint["digital"]
        },
        {
            "Category": "Total",
            "Value": footprint["total"]
        }
    ])
    st.dataframe(footprint_df, hide_index=True)

    # Show contextual knowledge
    st.subheader("Contextual Knowledge")
    st.write(result["knowledge"])

    # Show ethical check
    st.subheader("Ethical Check")
    ethics = result["ethics"]
    st.write(f"Status: {ethics['status']}")
    if ethics["status"] == "warning":
        st.write(f"Reason: {ethics['reason']}")

    # Explanation and motivation
    st.subheader("Explanation")
    st.write(result["explanation"])

    st.subheader("Motivational Message")
    st.write(result["motivation"])

    # Raw result table
    st.subheader("Raw Result Data")
    df = pd.DataFrame([result])
    st.dataframe(df)
else:
    st.info("Select a profile and context, then click the button to generate a recommendation.")