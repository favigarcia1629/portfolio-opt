import dash
from dash import dcc, html, Input, Output, callback
import plotly.graph_objects as go
import plotly.express as px
import yfinance as yf
import pandas as pd
import numpy as np

app = dash.Dash(__name__)

NUM_PORTFOLIOS = 5000
RISK_FREE_RATE = 0.05
FONT = "Inter, system-ui, sans-serif"

TICKER_OPTIONS = [
    # Tech
    {"label": "AAPL — Apple", "value": "AAPL"},
    {"label": "MSFT — Microsoft", "value": "MSFT"},
    {"label": "GOOGL — Alphabet", "value": "GOOGL"},
    {"label": "NVDA — NVIDIA", "value": "NVDA"},
    {"label": "META — Meta", "value": "META"},
    {"label": "AMZN — Amazon", "value": "AMZN"},
    {"label": "TSLA — Tesla", "value": "TSLA"},
    {"label": "AMD — AMD", "value": "AMD"},
    {"label": "INTC — Intel", "value": "INTC"},
    {"label": "CRM — Salesforce", "value": "CRM"},
    # Finance
    {"label": "JPM — JPMorgan Chase", "value": "JPM"},
    {"label": "BAC — Bank of America", "value": "BAC"},
    {"label": "GS — Goldman Sachs", "value": "GS"},
    {"label": "BRK-B — Berkshire Hathaway", "value": "BRK-B"},
    {"label": "V — Visa", "value": "V"},
    {"label": "MA — Mastercard", "value": "MA"},
    # Healthcare
    {"label": "JNJ — Johnson & Johnson", "value": "JNJ"},
    {"label": "UNH — UnitedHealth", "value": "UNH"},
    {"label": "PFE — Pfizer", "value": "PFE"},
    {"label": "ABBV — AbbVie", "value": "ABBV"},
    # Energy
    {"label": "XOM — ExxonMobil", "value": "XOM"},
    {"label": "CVX — Chevron", "value": "CVX"},
    # Consumer
    {"label": "WMT — Walmart", "value": "WMT"},
    {"label": "COST — Costco", "value": "COST"},
    {"label": "MCD — McDonald's", "value": "MCD"},
    {"label": "KO — Coca-Cola", "value": "KO"},
    {"label": "NKE — Nike", "value": "NKE"},
    # ETFs
    {"label": "SPY — S&P 500 ETF", "value": "SPY"},
    {"label": "QQQ — Nasdaq ETF", "value": "QQQ"},
    {"label": "GLD — Gold ETF", "value": "GLD"},
    {"label": "TLT — 20yr Treasury ETF", "value": "TLT"},
    # Crypto
    {"label": "BTC-USD — Bitcoin", "value": "BTC-USD"},
    {"label": "ETH-USD — Ethereum", "value": "ETH-USD"},
]

CARD_STYLE = {
    "backgroundColor": "#1e293b",
    "borderRadius": "8px",
    "padding": "20px",
    "textAlign": "center",
    "flex": "1",
    "margin": "0 10px",
    "border": "1px solid #334155"
}

def get_stock_data(tickers, period="2y"):
    data = yf.download(tickers, period=period, auto_adjust=True)["Close"]
    returns = data.pct_change().dropna()
    return data, returns

def run_monte_carlo(returns):
    num_assets = len(returns.columns)
    mean_returns = returns.mean() * 252
    cov_matrix = returns.cov() * 252

    results = np.zeros((3, NUM_PORTFOLIOS))
    weights_record = []

    for i in range(NUM_PORTFOLIOS):
        weights = np.random.random(num_assets)
        weights /= np.sum(weights)
        weights_record.append(weights)

        port_return = np.dot(weights, mean_returns)
        port_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        sharpe = (port_return - RISK_FREE_RATE) / port_volatility

        results[0, i] = port_volatility
        results[1, i] = port_return
        results[2, i] = sharpe

    return results, weights_record, mean_returns, cov_matrix

app.layout = html.Div([
    html.H1("Portfolio Optimizer", style={
        "textAlign": "center", "color": "#f59e0b",
        "fontFamily": FONT, "fontSize": "2.2rem",
        "marginBottom": "4px", "paddingTop": "20px"
    }),
    html.P("Modern Portfolio Theory — Markowitz Efficient Frontier", style={
        "textAlign": "center", "color": "#94a3b8", "fontFamily": FONT,
        "marginTop": "0", "marginBottom": "30px"
    }),

    html.Div([
        html.Label("Select stocks to optimize:", style={"color": "#94a3b8", "fontSize": "0.85rem", "display": "block", "marginBottom": "8px"}),
        dcc.Dropdown(
            id="ticker-dropdown",
            options=TICKER_OPTIONS,
            value=["AAPL", "MSFT", "GOOGL", "JPM", "XOM"],
            multi=True,
            placeholder="Search and select stocks...",
            style={"backgroundColor": "#1e293b", "color": "#0f172a", "borderRadius": "4px", "marginBottom": "8px"}
        ),
        html.P("Tip: you can also type any valid Yahoo Finance ticker (e.g. PLTR, SOFI, BTC-USD) directly into the search box above.",
               style={"color": "#475569", "fontSize": "0.78rem", "margin": "6px 0 16px 0", "fontStyle": "italic"}),
        html.Button("Run Optimization", id="run-button", n_clicks=0,
                    style={"backgroundColor": "#f59e0b", "color": "#0f172a", "padding": "10px 24px",
                           "border": "none", "cursor": "pointer", "fontWeight": "bold",
                           "borderRadius": "4px", "fontSize": "1rem"}),
    ], style={"width": "60%", "margin": "0 auto 30px auto"}),

    html.Div(id="stats-row", style={"display": "none"}),

    html.Div(id="output-section", children=[
        dcc.Graph(id="frontier-chart"),
        dcc.Graph(id="weights-chart"),
    ]),

], style={"backgroundColor": "#0f172a", "minHeight": "100vh", "padding": "0 40px 40px 40px", "fontFamily": FONT})


@callback(
    Output("frontier-chart", "figure"),
    Output("weights-chart", "figure"),
    Output("stats-row", "children"),
    Output("stats-row", "style"),
    Input("run-button", "n_clicks"),
    Input("ticker-dropdown", "value"),
    prevent_initial_call=True
)
def update_charts(n_clicks, tickers):
    if not tickers or len(tickers) < 2:
        empty = go.Figure()
        empty.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#1e293b", font=dict(color="#94a3b8", family=FONT))
        return empty, empty, [], {"display": "none"}

    data, returns = get_stock_data(tickers)
    results, weights_record, mean_returns, cov_matrix = run_monte_carlo(returns)

    best_idx = np.argmax(results[2])
    best_vol = results[0, best_idx]
    best_ret = results[1, best_idx]
    best_sharpe = results[2, best_idx]

    stats = [
        ("Annual Return", f"{best_ret:.1%}", "#22c55e"),
        ("Annual Volatility", f"{best_vol:.1%}", "#f59e0b"),
        ("Sharpe Ratio", f"{best_sharpe:.2f}", "#38bdf8"),
    ]
    cards = [
        html.Div([
            html.P(label, style={"color": "#94a3b8", "margin": "0", "fontSize": "0.8rem", "textTransform": "uppercase", "letterSpacing": "1px"}),
            html.H2(value, style={"color": color, "margin": "8px 0 0 0", "fontFamily": FONT, "fontSize": "1.8rem"}),
        ], style=CARD_STYLE)
        for label, value, color in stats
    ]

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=results[0], y=results[1],
        mode="markers",
        marker=dict(color=results[2], colorscale="Viridis", showscale=True,
                    size=4, opacity=0.6,
                    colorbar=dict(title="Sharpe Ratio", tickfont=dict(color="#e2e8f0", family=FONT), x=-0.15)),
        text=[f"Return: {r:.1%}<br>Volatility: {v:.1%}<br>Sharpe: {s:.2f}"
              for r, v, s in zip(results[1], results[0], results[2])],
        hoverinfo="text",
        name="Portfolios"
    ))
    fig1.add_trace(go.Scatter(
        x=[best_vol], y=[best_ret],
        mode="markers+text",
        marker=dict(color="#f43f5e", size=16, symbol="star"),
        text=["  Max Sharpe"], textposition="middle right",
        textfont=dict(color="#f43f5e", size=12),
        name="Max Sharpe"
    ))
    fig1.update_layout(
        title=dict(text="Efficient Frontier — 5,000 Random Portfolios", font=dict(size=16, color="#e2e8f0")),
        xaxis=dict(title="Annual Volatility (Risk)", tickformat=".0%", gridcolor="#334155", color="#94a3b8"),
        yaxis=dict(title="Annual Return", tickformat=".0%", gridcolor="#334155", color="#94a3b8"),
        paper_bgcolor="#0f172a", plot_bgcolor="#1e293b",
        font=dict(color="#e2e8f0", family=FONT),
        legend=dict(bgcolor="#1e293b", bordercolor="#334155", orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
        margin=dict(t=50, b=50, l=60, r=20),
        height=450
    )

    best_weights = weights_record[best_idx]
    fig2 = go.Figure(go.Bar(
        x=tickers, y=best_weights,
        marker_color="#f59e0b",
        text=[f"{w:.1%}" for w in best_weights],
        textposition="outside",
        textfont=dict(color="#e2e8f0", family=FONT)
    ))
    fig2.update_layout(
        title=dict(text="Optimal Portfolio Weights (Max Sharpe)", font=dict(size=16, color="#e2e8f0")),
        yaxis=dict(title="Allocation", tickformat=".0%", gridcolor="#334155", color="#94a3b8", range=[0, max(best_weights) * 1.2]),
        xaxis=dict(color="#94a3b8"),
        paper_bgcolor="#0f172a", plot_bgcolor="#1e293b",
        font=dict(color="#e2e8f0", family=FONT),
        margin=dict(t=50, b=50, l=60, r=20),
        height=380
    )

    stats_style = {
        "display": "flex", "flexDirection": "row",
        "justifyContent": "center", "marginBottom": "30px",
        "maxWidth": "800px", "margin": "0 auto 30px auto"
    }

    return fig1, fig2, cards, stats_style


if __name__ == "__main__":
    app.run(debug=True)
