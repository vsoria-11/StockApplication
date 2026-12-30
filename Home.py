# [AI-GENERATED]
"""Start here: sets up the page, the look and the menu. Each page lives in the views folder."""
import streamlit as st

from core.ui import APP_NAME, CSS

st.set_page_config(page_title=f"{APP_NAME}: stock ratings you can check", page_icon=":material/balance:", layout="wide")
st.html(CSS)

st.logo("static/logo.svg", size="large")
page = st.navigation([
    st.Page("views/analyze.py", title="Analyze", icon=":material/search:", default=True),
    st.Page("views/compare.py", title="Compare", icon=":material/stacked_bar_chart:"),
    st.Page("views/plan.py", title="Plan", icon=":material/account_balance_wallet:"),
    st.Page("views/track_record.py", title="Track record", icon=":material/fact_check:"),
    st.Page("views/method.py", title="Method", icon=":material/menu_book:"),
], position="top")
page.run()
