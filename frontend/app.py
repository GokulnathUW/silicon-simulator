"""Ask for the simulation name."""

import streamlit as st


def print_simulation_name() -> None:
    """Print the simulation name after the field is submitted."""
    print(st.session_state.simulation_name, flush=True)


# The name field commits when the user presses Enter.
_, center, _ = st.columns([1, 2, 1])
with center:
    st.markdown("<h1 style='text-align: center;'>Welcome</h1>", unsafe_allow_html=True)
    st.text_input(
        "What do you want to call this simulation",
        key="simulation_name",
        on_change=print_simulation_name,
    )
