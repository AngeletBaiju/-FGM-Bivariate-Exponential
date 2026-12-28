import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="FGM Bivariate Exponential Exhibition",
    page_icon="📊",
    layout="wide"
)

st.title("📊 FGM Bivariate Exponential Distribution")

st.markdown("""
### Interactive Mathematical Exhibition
Explore the dependence structure, probability density,
cumulative distribution and conditional behaviour
of the FGM Bivariate Exponential Distribution.
""")

st.divider()

# --------------------------------------------------
# MATHEMATICAL FUNCTIONS
# --------------------------------------------------

def joint_pdf(x, y, alpha):
    return np.exp(-x-y) * (
        1 + alpha *
        (2*np.exp(-x)-1) *
        (2*np.exp(-y)-1)
    )

def joint_cdf(x, y, alpha):
    return (
        (1-np.exp(-x)) *
        (1-np.exp(-y)) *
        (1+alpha*np.exp(-x-y))
    )

# --------------------------------------------------
# PARAMETERS
# --------------------------------------------------

alpha = st.slider(
    "Choose dependence parameter α",
    min_value=-1.0,
    max_value=1.0,
    value=0.0,
    step=0.05
)

x = np.linspace(0, 5, 65)
y = np.linspace(0, 5, 65)
X, Y = np.meshgrid(x, y)

Z = joint_pdf(X, Y, alpha)

# --------------------------------------------------
# LIVE STATISTICAL INDICATORS
# --------------------------------------------------

st.subheader("1. Live Statistical Properties")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Mean X", "1.000")
c2.metric("Mean Y", "1.000")
c3.metric("Covariance", f"{alpha/4:.3f}")
c4.metric("Correlation", f"{alpha/4:.3f}")

st.caption(
    "Both marginal distributions are Exp(1), "
    "regardless of the value of α."
)

# --------------------------------------------------
# DEPENDENCE INTERPRETATION
# --------------------------------------------------

st.subheader("2. Understanding Dependence")

if alpha < -0.001:
    st.info(
        "Negative dependence: larger values of one "
        "variable tend to be associated with smaller "
        "values of the other."
    )
elif alpha > 0.001:
    st.success(
        "Positive dependence: the variables exhibit "
        "positive association."
    )
else:
    st.info(
        "Independence: α = 0, so the joint density "
        "is the product of the marginal densities."
    )

st.metric(
    "Density at the origin f(0,0)",
    f"{joint_pdf(0, 0, alpha):.3f}"
)

st.divider()

# --------------------------------------------------
# THREE 3D PDF SURFACES
# --------------------------------------------------

st.subheader("3. Comparison of Three 3D PDF Surfaces")

fig = make_subplots(
    rows=1,
    cols=3,
    specs=[[{"type": "surface"},
            {"type": "surface"},
            {"type": "surface"}]],
    subplot_titles=[
        "α = -1",
        "α = 0",
        "α = +1"
    ]
)

for i, a in enumerate([-1, 0, 1], start=1):

    Zi = joint_pdf(X, Y, a)

    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Zi,
            colorscale="Viridis",
            showscale=False
        ),
        row=1,
        col=i
    )

fig.update_layout(
    height=480,
    title="Effect of Dependence Parameter on Joint PDF",
    margin=dict(l=0, r=0, t=70, b=0)
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# INTERACTIVE 3D PDF
# --------------------------------------------------

st.subheader("4. Interactive 3D PDF Surface")

fig = go.Figure(
    data=[
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            colorscale="Viridis",
            colorbar=dict(title="Density")
        )
    ]
)

fig.update_layout(
    title=f"Joint PDF for α = {alpha:.2f}",
    scene=dict(
        xaxis_title="X",
        yaxis_title="Y",
        zaxis_title="Probability Density",
        camera=dict(eye=dict(x=1.6, y=1.6, z=1.1))
    ),
    height=600
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# ANIMATED 3D PDF
# --------------------------------------------------

st.subheader("5. Animated Dependence Transformation")

st.write(
    "Press Play to observe how the joint PDF changes "
    "as α moves from -1 to +1."
)

alphas = np.round(np.linspace(-1, 1, 21), 2)

frames = []

for a in alphas:
    frames.append(
        go.Frame(
            data=[
                go.Surface(
                    x=X,
                    y=Y,
                    z=joint_pdf(X, Y, a),
                    colorscale="Viridis",
                    cmin=0,
                    cmax=2
                )
            ],
            name=str(a)
        )
    )

animation_fig = go.Figure(
    data=[
        go.Surface(
            x=X,
            y=Y,
            z=joint_pdf(X, Y, -1),
            colorscale="Viridis",
            cmin=0,
            cmax=2
        )
    ],
    frames=frames
)

animation_fig.update_layout(
    title="FGM PDF: α from -1 to +1",
    scene=dict(
        xaxis_title="X",
        yaxis_title="Y",
        zaxis_title="Density",
        zaxis=dict(range=[0, 2])
    ),
    height=600,
    updatemenus=[
        dict(
            type="buttons",
            showactive=False,
            buttons=[
                dict(
                    label="▶ Play",
                    method="animate",
                    args=[
                        None,
                        {
                            "frame": {
                                "duration": 350,
                                "redraw": True
                            },
                            "fromcurrent": True
                        }
                    ]
                ),
                dict(
                    label="⏸ Pause",
                    method="animate",
                    args=[
                        [None],
                        {
                            "frame": {"duration": 0},
                            "mode": "immediate"
                        }
                    ]
                )
            ]
        )
    ],
    sliders=[
        dict(
            steps=[
                dict(
                    method="animate",
                    args=[
                        [str(a)],
                        {
                            "mode": "immediate",
                            "frame": {
                                "duration": 0,
                                "redraw": True
                            }
                        }
                    ],
                    label=str(a)
                )
                for a in alphas
            ],
            currentvalue={"prefix": "α = "}
        )
    ]
)

st.plotly_chart(
    animation_fig,
    use_container_width=True
)

# --------------------------------------------------
# CONTOUR PLOT COMPARISON
# --------------------------------------------------

st.subheader("6. Contour Plot Comparison")

fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=[
        "α = -1",
        "α = 0",
        "α = +1"
    ]
)

for i, a in enumerate([-1, 0, 1], start=1):

    Zi = joint_pdf(X, Y, a)

    fig.add_trace(
        go.Contour(
            x=x,
            y=y,
            z=Zi,
            colorscale="Viridis",
            showscale=(i == 3)
        ),
        row=1,
        col=i
    )

fig.update_layout(
    height=420,
    title="Dependence Patterns Through Contours"
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# JOINT CDF
# --------------------------------------------------

st.subheader("7. Joint Cumulative Distribution Function")

CDF = joint_cdf(X, Y, alpha)

fig = go.Figure(
    data=[
        go.Surface(
            x=X,
            y=Y,
            z=CDF,
            colorscale="Plasma"
        )
    ]
)

fig.update_layout(
    title=f"Joint CDF for α = {alpha:.2f}",
    scene=dict(
        xaxis_title="X",
        yaxis_title="Y",
        zaxis_title="CDF"
    ),
    height=500
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# MARGINAL DISTRIBUTIONS
# --------------------------------------------------

st.subheader("8. Marginal Distributions")

t = np.linspace(0, 5, 200)
marginal = np.exp(-t)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=t,
        y=marginal,
        name="Marginal X",
        mode="lines"
    )
)

fig.add_trace(
    go.Scatter(
        x=t,
        y=marginal,
        name="Marginal Y",
        mode="lines",
        line=dict(dash="dash")
    )
)

fig.update_layout(
    title="Marginal Exponential Distributions",
    xaxis_title="Value",
    yaxis_title="Density",
    height=400
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# CONDITIONAL DISTRIBUTION
# --------------------------------------------------

st.subheader("9. Conditional Distribution")

x0 = st.slider(
    "Select a fixed value of X",
    min_value=0.1,
    max_value=4.0,
    value=1.0,
    step=0.1
)

conditional = np.exp(-t) * (
    1 + alpha *
    (2*np.exp(-x0)-1) *
    (2*np.exp(-t)-1)
)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=t,
        y=conditional,
        mode="lines",
        name="Conditional density",
        line=dict(width=3)
    )
)

fig.update_layout(
    title=f"Conditional Density of Y given X = {x0:.1f}",
    xaxis_title="Y",
    yaxis_title="Conditional Density",
    height=400
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# MATHEMATICAL EXPLANATION
# --------------------------------------------------

st.subheader("10. Mathematical Model")

st.latex(
    r"f(x,y)=e^{-x-y}"
    r"\left[1+\alpha(2e^{-x}-1)(2e^{-y}-1)\right]"
)

st.latex(
    r"F(x,y)=(1-e^{-x})(1-e^{-y})"
    r"(1+\alpha e^{-x-y})"
)

st.latex(
    r"\operatorname{Cov}(X,Y)"
    r"=\operatorname{Corr}(X,Y)=\frac{\alpha}{4}"
)

st.markdown("""
**Theoretical properties**

- X and Y each follow an Exponential(1) marginal distribution.
- E(X) = E(Y) = 1.
- Var(X) = Var(Y) = 1.
- α = 0 represents independence.
- The correlation ranges from -0.25 to +0.25.
""")

st.divider()

st.success(
    "Thank you for exploring the FGM Bivariate "
    "Exponential Distribution!"
)

st.caption(
    "M.Sc. Statistics | Rajagiri College of Social Sciences"
)
