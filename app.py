import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

st.set_page_config(
    page_title="FGM Bivariate Exponential",
    page_icon="📊",
    layout="wide"
)

st.title("📊 FGM Bivariate Exponential Distribution")
st.markdown("""
### Interactive Mathematical Exhibition
Explore the joint PDF, joint CDF, marginal distributions,
conditional distributions and dependence structure.
""")

alpha = st.slider(
    "Select dependence parameter (α)",
    min_value=-1.0,
    max_value=1.0,
    value=0.0,
    step=0.1
)

x = np.linspace(0, 5, 100)
y = np.linspace(0, 5, 100)
X, Y = np.meshgrid(x, y)

# Joint probability density function
Z = np.exp(-X-Y) * (
    1 + alpha*(2*np.exp(-X)-1)*(2*np.exp(-Y)-1)
)

# Joint cumulative distribution function
CDF = (1-np.exp(-X))*(1-np.exp(-Y))*(
    1+alpha*np.exp(-X-Y)
)

st.subheader("1. Joint Probability Density Function")

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(X, Y, Z, cmap="viridis")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Density")
ax.set_title(f"FGM Joint PDF (α={alpha:.1f})")
st.pyplot(fig)
plt.close(fig)

st.subheader("2. Contour Plot")

fig, ax = plt.subplots(figsize=(7, 5))
contour = ax.contourf(X, Y, Z, levels=25, cmap="viridis")
fig.colorbar(contour, ax=ax, label="Density")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Joint PDF Contours")
st.pyplot(fig)
plt.close(fig)

st.subheader("3. Joint Cumulative Distribution Function")

fig, ax = plt.subplots(figsize=(7, 5))
contour = ax.contourf(X, Y, CDF, levels=25, cmap="plasma")
fig.colorbar(contour, ax=ax, label="CDF")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Joint CDF")
st.pyplot(fig)
plt.close(fig)

st.subheader("4. Conditional Distribution")

x0 = st.slider("Choose X value", 0.1, 4.0, 1.0)

conditional = np.exp(-y) * (
    1 + alpha*(2*np.exp(-x0)-1)*(2*np.exp(-y)-1)
)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(y, conditional, linewidth=2)
ax.set_xlabel("Y")
ax.set_ylabel("Conditional density")
ax.set_title(f"Distribution of Y given X={x0:.1f}")
ax.grid()
st.pyplot(fig)
plt.close(fig)

st.subheader("5. Theoretical Statistical Properties")

col1, col2, col3 = st.columns(3)
col1.metric("Mean of X", "1.000")
col2.metric("Mean of Y", "1.000")
col3.metric("Correlation", f"{alpha/4:.3f}")

col4, col5 = st.columns(2)
col4.metric("Variance of X", "1.000")
col5.metric("Variance of Y", "1.000")

st.info(
    "The theoretical covariance and Pearson correlation "
    "are both α/4. When α = 0, X and Y are independent."
)

st.subheader("6. Mathematical Model")

st.latex(
    r"f(x,y)=e^{-x-y}"
    r"\left[1+\alpha(2e^{-x}-1)(2e^{-y}-1)\right]"
)

st.write("Support: x ≥ 0, y ≥ 0 and −1 ≤ α ≤ 1.")

st.success("Interactive FGM Distribution Exhibition")
st.caption("M.Sc. Statistics | Rajagiri College of Social Sciences")
st.subheader("7. FGM Bivariate Distribution Animation")

st.write(
    "Observe how the joint probability density "
    "changes as the dependence parameter α varies."
)

st.video("FGM_Bivariate_Animation.mp4")
