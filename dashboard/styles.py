"""
Custom Dark Cyber SOC Theme & CSS Styling for Streamlit.
"""

DARK_SOC_CSS = """
<style>
    /* Dark SOC Theme Colors */
    .stApp {
        background-color: #0b0f19;
        color: #c9d1d9;
    }
    
    /* Headers */
    h1, h2, h3, h4 {
        color: #58a6ff !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }

    /* Metric Cards */
    div[data-testid="stMetricValue"] {
        font-size: 2.2rem !important;
        font-weight: 700 !important;
        color: #38bdf8 !important;
    }

    /* Risk Badges */
    .badge-critical {
        background-color: #7f1d1d;
        color: #f87171;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
    }
    .badge-high {
        background-color: #7c2d12;
        color: #fb923c;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
    }
    .badge-medium {
        background-color: #713f12;
        color: #facc15;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
    }
    .badge-low {
        background-color: #14532d;
        color: #4ade80;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
    }
</style>
"""
