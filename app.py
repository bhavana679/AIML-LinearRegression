import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from typing import Tuple, Dict
import time

# Page config
st.set_page_config(
    page_title="Linear Regression Interactive Demo",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title(":brain: Linear Regression: Visual & Interactive Learning")
st.markdown("---")

def generate_data(n_points: int = 100, m_true: float = 2.0, b_true: float = 1.0, 
                  noise_level: float = 0.5, seed: int = 42, add_outliers: bool = False, 
                  outlier_prob: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic dataset: y = mx + b + noise
    """
    np.random.seed(seed)
    X = np.sort(np.random.uniform(-3, 3, n_points))
    
    # Base line
    y_true = m_true * X + b_true
    
    # Gaussian noise
    noise = np.random.normal(0, noise_level, n_points)
    y_noisy = y_true + noise
    
    # Add outliers
    if add_outliers:
        outlier_mask = np.random.random(n_points) < outlier_prob
        y_noisy[outlier_mask] += np.random.choice([-3*noise_level, 3*noise_level], 
                                                 np.sum(outlier_mask))
    
    return X, y_noisy

def compute_linear_regression(X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Compute exact linear regression coefficients using normal equation."""
    X_design = np.vstack([X, np.ones(len(X))]).T
    coeffs = np.linalg.lstsq(X_design, y, rcond=None)[0]
    return coeffs[0], coeffs[1]

def compute_mse(X: np.ndarray, y: np.ndarray, m: float, b: float) -> float:
    """Compute Mean Squared Error."""
    y_pred = m * X + b
    return np.mean((y - y_pred) ** 2)

def gradient_step(X: np.ndarray, y: np.ndarray, m: float, b: float, lr: float) -> Tuple[float, float]:
    """Single gradient descent step for batch GD."""
    n = len(X)
    y_pred = m * X + b
    error = y - y_pred
    
    # Gradients
    dm = (-2/n) * np.sum(X * error)
    db = (-2/n) * np.sum(error)
    
    # Update
    m_new = m - lr * dm
    b_new = b - lr * db
    
    return m_new, b_new

def gradient_descent(X: np.ndarray, y: np.ndarray, m_init: float, b_init: float, 
                    lr: float, n_iters: int, verbose: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batch gradient descent."""
    m_history = np.zeros(n_iters)
    b_history = np.zeros(n_iters)
    loss_history = np.zeros(n_iters)
    
    m, b = m_init, b_init
    for i in range(n_iters):
        m, b = gradient_step(X, y, m, b, lr)
        m_history[i] = m
        b_history[i] = b
        loss_history[i] = compute_mse(X, y, m, b)
        
        if verbose and i % 100 == 0:
            print(f"Iter {i}: m={m:.3f}, b={b:.3f}, loss={loss_history[i]:.3f}")
    
    return m_history, b_history, loss_history

def compute_loss_surface(X: np.ndarray, y: np.ndarray, m_range: Tuple[float, float], 
                        b_range: Tuple[float, float], resolution: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute loss surface J(m,b) over parameter grid."""
    m_grid = np.linspace(*m_range, resolution)
    b_grid = np.linspace(*b_range, resolution)
    M, B = np.meshgrid(m_grid, b_grid)
    
    # Vectorized MSE computation
    J = np.zeros_like(M)
    for i in range(resolution):
        for j in range(resolution):
            y_pred = M[i,j] * X + B[i,j]
            J[i,j] = np.mean((y - y_pred)**2)
    
    return M, B, J

# Sidebar controls
st.sidebar.header(":bar_chart: Model Parameters")
m_true = st.sidebar.slider("Slope (m)", -5.0, 5.0, 2.0, 0.1)
b_true = st.sidebar.slider("Intercept (b)", -5.0, 5.0, 1.0, 0.1)
noise_level = st.sidebar.slider("Noise Level", 0.0, 2.0, 0.5, 0.05)

st.sidebar.header(":target: Optimization")
lr = st.sidebar.slider("Learning Rate", 0.001, 0.5, 0.01, 0.001)
n_iters = st.sidebar.slider("Iterations", 50, 2000, 1000, 50)

st.sidebar.header(":wrench: Data Options")
n_points = st.sidebar.slider("Dataset Size", 50, 1000, 100, 10)
seed = st.sidebar.number_input("Random Seed", 0, 10000, 42)

uploaded_file = st.sidebar.file_uploader("Upload CSV (X,y columns)", type=['csv'])

add_outliers = st.sidebar.checkbox("Add Outliers", value=False)
show_true_line = st.sidebar.checkbox("Show True Line", value=True)
reset_params = st.sidebar.button(":arrows_counterclockwise: Reset Parameters")

if reset_params:
    st.rerun()

# Load or generate data
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    X = df['X'].values
    y = df['y'].values
    st.sidebar.success(f":white_check_mark: Loaded {len(X)} points from uploaded file")
else:
    X, y = generate_data(
        n_points=n_points,
        m_true=m_true,
        b_true=b_true,
        noise_level=noise_level,
        seed=seed,
        add_outliers=add_outliers
    )
    st.sidebar.info(f":arrows_counterclockwise: Synthetic data: {len(X)} points")

# Compute exact solution for comparison
m_exact, b_exact = compute_linear_regression(X, y)

# Main tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Data & Fit", "Errors", "Loss Surface", 
                                             "Gradient Descent", "Learning Rates", "Noise & Outliers"])

with tab1:
    st.header("1. Data & Linear Fit")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("""
        **Key Insight**: 
        - Blue dots: Your training data with noise
        - Orange line: Current model fit (m, b from sliders)
        - Green dashed: Exact least-squares solution
        - Black dashed: True underlying line (if shown)
        """)
    
    with col2:
        current_mse = compute_mse(X, y, m_true, b_true)
        exact_mse = compute_mse(X, y, m_exact, b_exact)
        st.metric("Current MSE", f"{current_mse:.3f}")
        st.metric("Optimal MSE", f"{exact_mse:.3f}")
    
    fig_data, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(X, y, alpha=0.7, s=30, color='blue', label='Data points')
    
    # Current model line
    x_plot = np.linspace(X.min()-0.5, X.max()+0.5, 100)
    y_current = m_true * x_plot + b_true
    ax.plot(x_plot, y_current, 'orange', linewidth=3, label=f'Current: y={m_true:.2f}x + {b_true:.2f}')
    
    # Exact solution
    y_exact = m_exact * x_plot + b_exact
    ax.plot(x_plot, y_exact, 'green', linewidth=2, linestyle='--', 
             label=f'Optimal: y={m_exact:.2f}x + {b_exact:.2f}')
    
    # True line
    if show_true_line:
        y_true_line = m_true * x_plot + b_true  # true is same as current sliders
        ax.plot(x_plot, y_true_line, 'black', linewidth=2, linestyle=':', 
                label='True line')
    
    ax.set_xlabel('X')
    ax.set_ylabel('y')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title('Linear Regression: Data and Model Fit')
    st.pyplot(fig_data)

with tab2:
    st.header("2. Error Analysis (Residuals)")
    
    st.markdown(r"""
    **Key Insight**:
    - Vertical red lines: Residuals (y_true - y_predicted)
    - Large residuals → Poor fit
    - Mean Squared Error (MSE) = average of squared residuals
    **Formula**: $MSE = \frac{1}{n} \sum (y_i - (mx_i + b))^2$
    """)
    
    y_pred = m_true * X + b_true
    residuals = y - y_pred
    
    fig_errors, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Residuals plot
    ax1.scatter(X, residuals, alpha=0.6, s=30, color='red')
    ax1.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Residuals')
    ax1.set_title('Residuals: y - ŷ')
    ax1.grid(True, alpha=0.3)
    
    # Histogram of residuals
    ax2.hist(residuals, bins=20, alpha=0.7, edgecolor='black')
    ax2.axvline(np.mean(residuals), color='red', linewidth=2, 
                label=f'Mean: {np.mean(residuals):.3f}')
    ax2.set_xlabel('Residual Value')
    ax2.set_ylabel('Frequency')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Residual Distribution')
    
    plt.tight_layout()
    st.pyplot(fig_errors)
    
    col1, col2, col3 = st.columns(3)
    with col1: st.metric("MSE", f"{compute_mse(X, y, m_true, b_true):.3f}")
    with col2: st.metric("RMSE", f"{np.sqrt(compute_mse(X, y, m_true, b_true)):.3f}")
    with col3: st.metric("Max |Residual|", f"{np.max(np.abs(residuals)):.3f}")

with tab3:
    st.header("3. Loss Surface in Parameter Space")
    
    st.markdown("""
    **Key Insight**:
    - Each point (m,b) → different model → different MSE (height)
    - Contours: Lines of equal loss
    - Dark regions: High loss (bad models)
    - Bright center: Optimal parameters (minimum loss)
    """)
    
    m_range = (-4, 4)
    b_range = (-3, 3)
    M, B, J = compute_loss_surface(X, y, m_range, b_range)
    
    fig_surface = go.Figure()
    
    # Contour plot
    fig_surface.add_trace(go.Contour(
        x=M[0, :],
        y=B[:, 0],
        z=J,
        colorscale='RdYlBu_r',
        contours=dict(showlines=False),
        colorbar=dict(title="MSE Loss")
    ))
    
    # Mark current parameters
    fig_surface.add_trace(go.Scatter(
        x=[m_true], y=[b_true],
        mode='markers+text',
        marker=dict(color='orange', size=15, symbol='diamond'),
        name='Current (m,b)',
        text=[f'(m={m_true:.2f}, b={b_true:.2f})'],
        textposition="top center",
        showlegend=True
    ))
    
    # Mark exact optimum
    fig_surface.add_trace(go.Scatter(
        x=[m_exact], y=[b_exact],
        mode='markers',
        marker=dict(color='green', size=12, symbol='x'),
        name='Optimal',
        showlegend=True
    ))
    
    fig_surface.update_layout(
        title="Loss Surface J(m,b) = MSE",
        xaxis_title="Slope m",
        yaxis_title="Intercept b",
        width=700, height=500
    )
    
    st.plotly_chart(fig_surface, use_container_width=True)
    
    # 3D surface (bonus)
    if st.checkbox("Show 3D Surface"):
        fig_3d = go.Figure(data=[go.Surface(z=J, x=M[0,:], y=B[:,0], colorscale='RdYlBu_r')])
        fig_3d.add_trace(go.Scatter3d(
            x=[m_true], y=[b_true], z=[compute_mse(X,y,m_true,b_true)],
            mode='markers+text', marker=dict(size=8, color='orange'),
            text=[f'Current'], textposition="top center"
        ))
        fig_3d.update_layout(title="3D Loss Surface", scene=dict(
            xaxis_title='m', yaxis_title='b', zaxis_title='MSE'))
        st.plotly_chart(fig_3d, use_container_width=True)

with tab4:
    st.header("4. Gradient Descent Optimization")
    
    st.markdown("""
    **Key Insight**:
    - **Gradient**: Points toward steepest *increase* in loss
    - **Update**: Parameters move *opposite* gradient direction
    - **Learning Rate**: Step size (too big → overshoot, too small → slow)
    
    **Formulas**:
    ```
    ∂J/∂m = (-2/n) Σ xᵢ(yᵢ - ẏᵢ)
    ∂J/∂b = (-2/n) Σ (yᵢ - ẏᵢ)
    m ← m - α * ∂J/∂m    (α = learning rate)
    ```
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        animate = st.button(":fast_forward: Run Gradient Descent")
        step_by_step = st.checkbox("Step-by-step (slower)")
        
        if animate or step_by_step:
            m_history, b_history, loss_history = gradient_descent(
                X, y, m_true*0.5, b_true*0.5, lr, n_iters//10 if step_by_step else n_iters
            )
            
            st.subheader("Loss vs Iterations")
            fig_loss = px.line(x=range(len(loss_history)), y=loss_history, 
                             title="Loss Decreasing", markers=False)
            fig_loss.update_layout(showmode='lines')
            st.plotly_chart(fig_loss, use_container_width=True)
    
    with col2:
        # Show path on contour
        M_path, B_path, J_path = compute_loss_surface(X, y, (-3,3), (0,3), 30)
        
        fig_path = go.Figure()
        fig_path.add_trace(go.Contour(x=M_path[0,:], y=B_path[:,0], z=J_path, 
                                    colorscale='RdYlBu_r', showscale=False))
        
        # Optimization path
        if 'm_history' in locals():
            fig_path.add_trace(go.Scatter(
                x=m_history, y=b_history,
                mode='lines+markers',
                line=dict(color='lime', width=4),
                marker=dict(size=6),
                name='GD Path'
            ))
        
        fig_path.add_trace(go.Scatter(x=[m_exact], y=[b_exact], mode='markers',
                                    marker=dict(color='green', size=12, symbol='star'),
                                    name='Optimum'))
        
        fig_path.update_layout(title="GD Path on Loss Surface", 
                             xaxis_title="m", yaxis_title="b")
        st.plotly_chart(fig_path, use_container_width=True)

with tab5:
    st.header("5. Learning Rate Analysis")
    
    st.markdown("""
    **Key Insight**:
    Too small α → *slow convergence*
    Good α → *smooth convergence*
    Too large α → *divergence/explosion*
    """)
    
    lrs_to_test = [0.001, 0.01, 0.05, 0.1]
    
    fig_lr_compare, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, test_lr in enumerate(lrs_to_test):
        try:
            _, _, loss_hist = gradient_descent(X, y, 0.0, 0.0, test_lr, 500)
            axes[i].plot(loss_hist)
            axes[i].set_title(f'α = {test_lr}')
            axes[i].set_yscale('log')
            axes[i].grid(True, alpha=0.3)
        except:
            axes[i].text(0.5, 0.5, 'DIVERGED!', ha='center', va='center', 
                        transform=axes[i].transAxes, fontsize=20, color='red')
            axes[i].set_title(f'α = {test_lr}')
    
    plt.tight_layout()
    st.pyplot(fig_lr_compare)

with tab6:
    st.header("6. Effect of Noise & Outliers")
    
    st.markdown("""
    **Key Insight**:
    - Noise → Spread around true line
    - Outliers → Pull regression line toward them
    - Robust regression needed for real-world data
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Current Data")
        X_clean, y_clean = generate_data(noise_level=noise_level/2, add_outliers=False)
        m_clean, b_clean = compute_linear_regression(X_clean, y_clean)
        
        fig_clean = go.Figure()
        fig_clean.add_trace(go.Scatter(x=X_clean, y=y_clean, mode='markers', 
                                     name='Clean Data'))
        fig_clean.add_trace(go.Scatter(x=np.linspace(X_clean.min(), X_clean.max(), 100), 
                                     y=m_clean * np.linspace(X_clean.min(), X_clean.max(), 100) + b_clean,
                                     mode='lines', name='Fit'))
        st.plotly_chart(fig_clean)
    
    with col2:
        st.subheader("With Noise/Outliers")
        fig_noisy = go.Figure()
        fig_noisy.add_trace(go.Scatter(x=X, y=y, mode='markers', 
                                     name='Noisy Data'))
        fig_noisy.add_trace(go.Scatter(x=np.linspace(X.min(), X.max(), 100), 
                                     y=m_exact * np.linspace(X.min(), X.max(), 100) + b_exact,
                                     mode='lines', name='Fit'))
        st.plotly_chart(fig_noisy)

st.markdown("---")
st.markdown("""
**Takeaways**:
1. Linear regression finds line minimizing squared errors
2. Gradient descent iteratively improves parameters
3. Learning rate critically affects convergence
4. Noise/outliers challenge model performance
5. Loss surface visualizes entire optimization landscape
""")
