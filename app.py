import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="The FGM Lab",
    page_icon="📈",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: #080719;
    color: #E8E9FF;
}
[data-testid="stSidebar"] {
    background: #11102A;
}
h1, h2, h3 {
    color: #EAF5FF;
}
p, label {
    color: #B9BDD9;
}
div[data-testid="stMetric"] {
    background: #15132F;
    border: 1px solid #34316B;
    padding: 17px;
    border-radius: 14px;
}
div[data-testid="stMetric"] label {
    color: #A9B5D9;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #48CFFF;
}
.stTabs [data-baseweb="tab"] {
    color: #B8B8D8;
    font-size: 16px;
}
.stTabs [aria-selected="true"] {
    color: #48CFFF !important;
}
.stButton button {
    background: #22204A;
    color: white;
    border: 1px solid #45417F;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MATHEMATICAL FUNCTIONS
# --------------------------------------------------
def pdf(x, y, a):
    return np.exp(-x-y) * (
        1 + a*(2*np.exp(-x)-1)*(2*np.exp(-y)-1)
    )

def cdf(x, y, a):
    return (
        (1-np.exp(-x))*(1-np.exp(-y)) *
        (1+a*np.exp(-x-y))
    )

def conditional_pdf(y, x0, a):
    return np.exp(-y) * (
        1+a*(2*np.exp(-x0)-1)*(2*np.exp(-y)-1)
    )

def simulate_fgm(n, a):
    # Rejection sampling from the FGM copula
    accepted_u = []
    accepted_v = []
    remaining = n

    while remaining > 0:
        batch = max(1000, int(remaining * 2.5))

        u = np.random.uniform(0, 1, batch)
        v = np.random.uniform(0, 1, batch)

        density = 1 + a*(1-2*u)*(1-2*v)
        probability = density / (1+abs(a))

        keep = np.random.uniform(0, 1, batch) < probability

        accepted_u.extend(u[keep])
        accepted_v.extend(v[keep])

        remaining = n-len(accepted_u)

    u = np.array(accepted_u[:n])
    v = np.array(accepted_v[:n])

    return -np.log1p(-u), -np.log1p(-v)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown("""
# The FGM Lab
### An Interactive Exploration of Bivariate Exponential Dependence

Explore how two exponential random variables behave together
through mathematical models, interactive visualizations and simulation.
""")

st.caption(
    "M.Sc. Statistics | Rajagiri College of Social Sciences"
)

st.divider()

# --------------------------------------------------
# SIDEBAR CONTROLS
# --------------------------------------------------
st.sidebar.title("⚙️ Experiment Controls")

alpha = st.sidebar.slider(
    "Dependence parameter (α)",
    min_value=-1.0,
    max_value=1.0,
    value=0.0,
    step=0.05
)

x0 = st.sidebar.slider(
    "Conditional value (X = x₀)",
    0.1, 5.0, 1.0, 0.1
)

sample_size = st.sidebar.select_slider(
    "Simulation sample size",
    options=[500, 1000, 2000, 5000, 10000],
    value=2000
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Quick parameter selection")

q1, q2, q3 = st.sidebar.columns(3)

if q1.button("-1"):
    st.session_state.alpha = -1.0
if q2.button("0"):
    st.session_state.alpha = 0.0
if q3.button("+1"):
    st.session_state.alpha = 1.0

# Use session state for the quick buttons on rerun
# The slider is the primary parameter control.

# --------------------------------------------------
# DATA
# --------------------------------------------------
x = np.linspace(0, 5, 100)
y = np.linspace(0, 5, 100)

X, Y = np.meshgrid(x, y)
Z = pdf(X, Y, alpha)
F = cdf(X, Y, alpha)

t = np.linspace(0, 5, 200)
marginal = np.exp(-t)
conditional = conditional_pdf(t, x0, alpha)

# --------------------------------------------------
# MAIN METRICS
# --------------------------------------------------
st.subheader("Statistical Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Mean X", "1.000")
c2.metric("Mean Y", "1.000")
c3.metric("Covariance", f"{alpha/4:.3f}")
c4.metric("Correlation", f"{alpha/4:.3f}")

if alpha > 0:
    st.success("Positive dependence: α > 0")
elif alpha < 0:
    st.warning("Negative dependence: α < 0")
else:
    st.info("Independence: α = 0")

# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------
studio, exhibition, duel, simulation, formula = st.tabs([
    "Studio",
    "Exhibition",
    "Duel",
    "Simulation",
    "Formula & Theory"
])

# --------------------------------------------------
# STUDIO: 3D PDF
# --------------------------------------------------
with studio:
    st.subheader("Joint Probability Density Surface")

    fig = go.Figure(data=[
        go.Surface(
            x=x,
            y=y,
            z=Z,
            colorscale="Turbo",
            colorbar=dict(title="Density"),
            contours={
                "z": {
                    "show": True,
                    "usecolormap": True,
                    "project_z": True
                }
            },
            hovertemplate=(
                "X: %{x:.2f}<br>"
                "Y: %{y:.2f}<br>"
                "Density: %{z:.4f}<extra></extra>"
            )
        )
    ])

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080719",
        plot_bgcolor="#080719",
        height=650,
        margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(
            bgcolor="#080719",
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="f(x,y)",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.1))
        )
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"Joint PDF for α = {alpha:.2f}. "
        "Rotate, zoom and hover over the surface to explore."
    )

    st.subheader("Dependence Interpretation")

    st.write(
        f"The selected alpha value is {alpha:.2f}. "
        f"The theoretical correlation is {alpha/4:.3f}."
    )

# --------------------------------------------------
# EXHIBITION
# --------------------------------------------------
with exhibition:
    st.subheader("Probability Distribution Gallery")

    left, right = st.columns(2)

    with left:
        fig = go.Figure(data=go.Contour(
            x=x,
            y=y,
            z=Z,
            colorscale="Turbo",
            contours=dict(coloring="heatmap"),
            colorbar=dict(title="Density")
        ))

        fig.update_layout(
            title="Joint PDF – Contour Plot",
            template="plotly_dark",
            paper_bgcolor="#080719",
            height=430
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = go.Figure(data=go.Contour(
            x=x,
            y=y,
            z=F,
            colorscale="Plasma",
            contours=dict(coloring="heatmap"),
            colorbar=dict(title="CDF")
        ))

        fig.update_layout(
            title="Joint CDF",
            template="plotly_dark",
            paper_bgcolor="#080719",
            height=430
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Marginal Distributions")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=t, y=marginal,
        name="fX(x)",
        line=dict(color="#38CFFF", width=3),
        fill="tozeroy"
    ))

    fig.add_trace(go.Scatter(
        x=t, y=marginal,
        name="fY(y)",
        line=dict(color="#B78CFF", width=3, dash="dash")
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080719",
        title="Marginal PDFs: Both follow Exp(1)",
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Conditional Distribution")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=t,
        y=conditional,
        mode="lines",
        name="f(y | x₀)",
        line=dict(color="#42D6FF", width=3),
        fill="tozeroy"
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080719",
        title=f"Conditional PDF: X = {x0:.1f}",
        xaxis_title="Y",
        yaxis_title="Conditional Density",
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# DUEL: COMPARE THREE VALUES
# --------------------------------------------------
with duel:
    st.subheader("Three Dependence Patterns")

    fig = go.Figure()

    for a in [-1, 0, 1]:
        Zi = pdf(X, Y, a)

        fig.add_trace(go.Surface(
            x=x,
            y=y,
            z=Zi,
            name=f"α = {a}",
            visible=(a == alpha if alpha in [-1, 0, 1] else False),
            showscale=False
        ))

    # Display all three as separate 3D surfaces
    fig = go.Figure()

    fig.add_trace(go.Surface(
        x=x, y=y, z=pdf(X, Y, -1),
        name="α = -1",
        colorscale="Blues",
        showscale=False
    ))

    fig.add_trace(go.Surface(
        x=x, y=y, z=pdf(X, Y, 0),
        name="α = 0",
        colorscale="Viridis",
        showscale=False,
        visible=False
    ))

    fig.add_trace(go.Surface(
        x=x, y=y, z=pdf(X, Y, 1),
        name="α = +1",
        colorscale="Plasma",
        showscale=False,
        visible=False
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080719",
        height=600,
        title="FGM Density Surface Comparison",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Density"
        ),
        updatemenus=[dict(
            type="buttons",
            direction="right",
            x=0.1,
            y=1.12,
            buttons=[
                dict(
                    label="α = -1",
                    method="update",
                    args=[{"visible": [True, False, False]}]
                ),
                dict(
                    label="α = 0",
                    method="update",
                    args=[{"visible": [False, True, False]}]
                ),
                dict(
                    label="α = +1",
                    method="update",
                    args=[{"visible": [False, False, True]}]
                )
            ]
        )]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    - **α = −1:** Maximum negative dependence.
    - **α = 0:** Independence.
    - **α = +1:** Maximum positive dependence.

    Note: These are the extreme parameter values of the FGM family,
    not perfect negative or positive correlation.
    """)

# --------------------------------------------------
# SIMULATION
# --------------------------------------------------
with simulation:
    st.subheader("Random Sample Exploration")

    if st.button("Generate New Sample", type="primary"):
        st.session_state.samples = simulate_fgm(
            sample_size, alpha
        )

    if "samples" not in st.session_state:
        st.session_state.samples = simulate_fgm(
            sample_size, alpha
        )

    sx, sy = st.session_state.samples

    fig = px.scatter(
        x=sx,
        y=sy,
        opacity=0.5,
        labels={"x": "X", "y": "Y"},
        title="Simulated Bivariate Exponential Data"
    )

    fig.update_traces(marker=dict(color="#36CFFF", size=5))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080719",
        height=550
    )

    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3 = st.columns(3)

    c1.metric("Sample size", f"{len(sx):,}")
    c2.metric("Sample correlation", f"{np.corrcoef(sx, sy)[0,1]:.3f}")
    c3.metric("Theoretical correlation", f"{alpha/4:.3f}")

    st.download_button(
        "Download simulated dataset",
        data="X,Y\n" + "\n".join(
            f"{a},{b}" for a, b in zip(sx, sy)
        ),
        file_name="FGM_simulated_data.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# FORMULA AND THEORY
# --------------------------------------------------
with formula:
    st.subheader("Mathematical Foundation")

    st.markdown("### Joint Probability Density Function")

    st.latex(
        r"f(x,y)=e^{-x-y}"
        r"[1+\alpha(2e^{-x}-1)(2e^{-y}-1)]"
    )

    st.markdown("### Joint Cumulative Distribution Function")

    st.latex(
        r"F(x,y)=(1-e^{-x})(1-e^{-y})"
        r"(1+\alpha e^{-x-y})"
    )

    st.markdown("### Marginal Distributions")

    st.latex(r"f_X(x)=e^{-x},\quad x\geq 0")
    st.latex(r"f_Y(y)=e^{-y},\quad y\geq 0")

    st.markdown("### Conditional Distribution")

    st.latex(
        r"f_{Y|X}(y|x)="
        r"e^{-y}[1+\alpha(2e^{-x}-1)(2e^{-y}-1)]"
    )

    st.markdown("### Statistical Properties")

    st.latex(r"E(X)=E(Y)=1")
    st.latex(r"\operatorname{Var}(X)=\operatorname{Var}(Y)=1")
    st.latex(r"\operatorname{Cov}(X,Y)=\frac{\alpha}{4}")
    st.latex(r"\rho_{XY}=\frac{\alpha}{4}")

    st.markdown("### Parameter Range")

    st.latex(r"-1\leq\alpha\leq 1")

    st.info(
        "The FGM family has limited dependence strength, "
        "with correlation ranging from -0.25 to +0.25."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()

st.markdown("""
<div style="text-align:center; padding:20px;">
    <h3 style="color:#48CFFF;">The FGM Lab</h3>
    <p>Exploring the Mathematics of Dependence</p>
    <p>M.Sc. Statistics | Rajagiri College of Social Sciences</p>
</div>
""", unsafe_allow_html=True)
