import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize

st.set_page_config(
    page_title="FGM Bivariate Exponential Exhibition",
    page_icon="📊",
    layout="wide"
)

st.title("📊 FGM Bivariate Exponential Distribution")
st.markdown("### Interactive Mathematical Exhibition")

# Mathematical functions
def pdf(x, y, a):
    return np.exp(-x-y) * (
        1 + a*(2*np.exp(-x)-1)*(2*np.exp(-y)-1)
    )

def cdf(x, y, a):
    return ((1-np.exp(-x))*(1-np.exp(-y)) *
            (1+a*np.exp(-x-y)))

# Parameter selection
alpha = st.slider(
    "Dependence parameter (α)",
    -1.0, 1.0, 0.0, 0.05
)

x = np.linspace(0, 5, 100)
y = np.linspace(0, 5, 100)
X, Y = np.meshgrid(x, y)
Z = pdf(X, Y, alpha)

# Statistical indicators
st.subheader("1. Statistical Properties")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Mean X", "1.000")
c2.metric("Mean Y", "1.000")
c3.metric("Covariance", f"{alpha/4:.3f}")
c4.metric("Correlation", f"{alpha/4:.3f}")

st.write(f"Density at origin: **{pdf(0, 0, alpha):.3f}**")

# Interpretation
if alpha < -0.001:
    st.info("Negative dependence")
elif alpha > 0.001:
    st.success("Positive dependence")
else:
    st.info("Independence: X and Y are independent.")

st.divider()

# PDF heatmap
st.subheader("2. Joint PDF – Interactive 2D Heatmap")

fig, ax = plt.subplots(figsize=(8, 5))
im = ax.contourf(X, Y, Z, levels=30, cmap="viridis")
fig.colorbar(im, ax=ax, label="Probability density")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title(f"Joint PDF (α = {alpha:.2f})")
st.pyplot(fig)
plt.close(fig)

# Three parameter comparison
st.subheader("3. Comparison of Dependence Patterns")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, a in zip(axes, [-1, 0, 1]):
    Zi = pdf(X, Y, a)
    im = ax.contourf(X, Y, Zi, levels=25, cmap="viridis")
    ax.set_title(f"α = {a}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

fig.colorbar(im, ax=axes, label="Density")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Animated 2D contour
st.subheader("4. Animated 2D Dependence Transformation")

if st.button("▶ Show animation"):
    placeholder = st.empty()
    progress = st.progress(0)

    for i, a in enumerate(np.linspace(-1, 1, 41)):
        fig, ax = plt.subplots(figsize=(7, 5))
        Zi = pdf(X, Y, a)

        im = ax.contourf(
            X, Y, Zi,
            levels=np.linspace(0, 2, 31),
            cmap="viridis",
            extend="max"
        )

        fig.colorbar(im, ax=ax, label="Density")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title(f"FGM Joint PDF | α = {a:.2f}")

        placeholder.pyplot(fig)
        plt.close(fig)
        progress.progress((i+1)/41)

    st.success("Animation sequence completed!")

# Joint CDF
st.subheader("5. Joint Cumulative Distribution Function")

F = cdf(X, Y, alpha)

fig, ax = plt.subplots(figsize=(8, 5))
im = ax.contourf(X, Y, F, levels=30, cmap="plasma")
fig.colorbar(im, ax=ax, label="CDF")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title(f"Joint CDF (α = {alpha:.2f})")
st.pyplot(fig)
plt.close(fig)

# Marginal distributions
st.subheader("6. Marginal Distributions")

t = np.linspace(0, 5, 200)
m = np.exp(-t)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, m, label="Marginal X", linewidth=2)
ax.plot(t, m, "--", label="Marginal Y", linewidth=2)
ax.set_xlabel("Value")
ax.set_ylabel("Density")
ax.set_title("Both Marginals Follow Exp(1)")
ax.legend()
ax.grid(alpha=0.3)
st.pyplot(fig)
plt.close(fig)

# Conditional distribution
st.subheader("7. Conditional Distribution")

x0 = st.slider(
    "Choose X value",
    0.1, 4.0, 1.0, 0.1
)

conditional = np.exp(-t) * (
    1 + alpha*(2*np.exp(-x0)-1)*(2*np.exp(-t)-1)
)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, conditional, linewidth=2)
ax.set_xlabel("Y")
ax.set_ylabel("Conditional density")
ax.set_title(f"Density of Y given X = {x0:.1f}")
ax.grid(alpha=0.3)
st.pyplot(fig)
plt.close(fig)

# Mathematical model
st.subheader("8. Mathematical Model")

st.latex(
    r"f(x,y)=e^{-x-y}"
    r"[1+\alpha(2e^{-x}-1)(2e^{-y}-1)]"
)

st.latex(
    r"F(x,y)=(1-e^{-x})(1-e^{-y})"
    r"(1+\alpha e^{-x-y})"
)

st.latex(
    r"\operatorname{Cov}(X,Y)="
    r"\operatorname{Corr}(X,Y)=\frac{\alpha}{4}"
)

st.markdown("""
**Theoretical properties**

- E(X) = E(Y) = 1
- Var(X) = Var(Y) = 1
- Cov(X,Y) = α/4
- Correlation = α/4
- α = 0 gives independence.
- Parameter range: -1 ≤ α ≤ 1.
""")

st.success("Thank you for exploring the FGM distribution!")

st.caption(
    "M.Sc. Statistics | Rajagiri College of Social Sciences"
)
