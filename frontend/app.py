"""Welcome page."""

import streamlit as st

# Center the Begin button in the page.
st.markdown(
    """
    <style>
    div.st-key-begin {
        margin-left: auto;
        margin-right: auto;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<h1 style='text-align: center;'>Welcome</h1>", unsafe_allow_html=True)
if st.button("Begin", key="begin"):
    st.switch_page("pages/simulation.py")
