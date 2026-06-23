import logging

import streamlit as st

try:
    import altair as alt
    import numpy as np
    import pandas as pd
except ImportError as e:
    st.error(
        f"Missing required package: {e.name}. "
        "Please install dependencies with `pip install -r requirements.txt`."
    )
    st.stop()

logger = logging.getLogger(__name__)

"""
# Welcome to Streamlit!

Edit `/streamlit_app.py` to customize this app to your heart's desire :heart:.
If you have any questions, checkout our [documentation](https://docs.streamlit.io) and [community
forums](https://discuss.streamlit.io).

In the meantime, below is an example of what you can do with just a few lines of code:
"""

num_points = st.slider("Number of points in spiral", 1, 10000, 1100)
num_turns = st.slider("Number of turns in spiral", 1, 300, 31)

try:
    indices = np.linspace(0, 1, num_points)
    theta = 2 * np.pi * num_turns * indices
    radius = indices

    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
except (ValueError, FloatingPointError) as e:
    logger.exception("Failed to compute spiral coordinates")
    st.error(f"Failed to compute spiral data: {e}")
    st.stop()

try:
    df = pd.DataFrame({
        "x": x,
        "y": y,
        "idx": indices,
        "rand": np.random.randn(num_points),
    })
except ValueError as e:
    logger.exception("Failed to build DataFrame")
    st.error(f"Failed to build data for chart: {e}")
    st.stop()

try:
    st.altair_chart(alt.Chart(df, height=700, width=700)
        .mark_point(filled=True)
        .encode(
            x=alt.X("x", axis=None),
            y=alt.Y("y", axis=None),
            color=alt.Color("idx", legend=None, scale=alt.Scale()),
            size=alt.Size("rand", legend=None, scale=alt.Scale(range=[1, 150])),
        ))
except (ValueError, TypeError) as e:
    logger.exception("Failed to render chart")
    st.error(f"Failed to render the spiral chart: {e}")
