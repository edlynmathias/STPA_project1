import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time

st.set_page_config(page_title="Stochastic Transportation Model", layout="wide")

st.title("🚛 Stochastic Transportation using Water Cycle Algorithm")
st.markdown("### 📊 Interactive, Presentation-Ready Dashboard")

# =============================================================
# SIDEBAR CONTROLS
# =============================================================
st.sidebar.header("⚙️ Model Controls")

n_simulations = st.sidebar.slider("Monte Carlo Runs", 1000, 20000, 10000)
iterations = st.sidebar.slider("WCA Iterations", 100, 2000, 800)

# =============================================================
# PARAMETER INPUTS
# =============================================================
st.sidebar.header("📦 Supply Parameters")

def param_inputs(name, default):
    st.sidebar.subheader(name)
    alpha = st.sidebar.slider(f"{name} α", 100, 1000, default["alpha"])
    beta  = st.sidebar.slider(f"{name} β", 1, 20, int(default["beta"]))
    gamma = st.sidebar.slider(f"{name} γ", 100, 1200, default["gamma"])
    eta   = st.sidebar.slider(f"{name} η", 0.8, 0.99, default["eta"])
    return {"alpha": alpha, "beta": beta, "gamma": gamma, "eta": eta}

def demand_inputs(name, default):
    st.sidebar.subheader(name)
    alpha = st.sidebar.slider(f"{name} α", 100, 1000, default["alpha"])
    beta  = st.sidebar.slider(f"{name} β", 1, 20, int(default["beta"]))
    gamma = st.sidebar.slider(f"{name} γ", 100, 1200, default["gamma"])
    delta = st.sidebar.slider(f"{name} δ", 0.8, 0.99, default["delta"])
    return {"alpha": alpha, "beta": beta, "gamma": gamma, "delta": delta}

# Defaults
supply_defaults = [
    {"alpha": 550, "beta": 5.8, "gamma": 650, "eta": 0.91},
    {"alpha": 650, "beta": 6.4, "gamma": 750, "eta": 0.92},
    {"alpha": 750, "beta": 7.2, "gamma": 850, "eta": 0.93},
]

demand_defaults = [
    {"alpha": 325, "beta": 6.2, "gamma": 725, "delta": 0.933},
    {"alpha": 425, "beta": 6.9, "gamma": 825, "delta": 0.902},
    {"alpha": 525, "beta": 7.3, "gamma": 925, "delta": 0.912},
    {"alpha": 625, "beta": 7.8, "gamma": 1025, "delta": 0.909},
]

supply_params = [param_inputs(f"Supply {i+1}", supply_defaults[i]) for i in range(3)]
demand_params = [demand_inputs(f"Demand {i+1}", demand_defaults[i]) for i in range(4)]

location_names = ["Bir", "Thakurdwara", "Dharamsala"]
dest_names = ["Delhi", "Punjab", "Rajasthan", "UP"]

# =============================================================
# FUNCTIONS
# =============================================================
def weibull_supply_bound(p):
    return p["alpha"] + p["beta"] * ((-np.log(p["eta"])) ** (1 / p["gamma"]))

def weibull_demand_bound(p):
    return p["alpha"] + p["beta"] * ((-np.log(1 - p["delta"])) ** (1 / p["gamma"]))

# =============================================================
# TABS UI
# =============================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Distributions",
    "🎲 Monte Carlo",
    "🌊 Optimization",
    "📊 Results"
])

# =============================================================
# TAB 1: DISTRIBUTIONS
# =============================================================
with tab1:
    st.subheader("Weibull Distributions")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, (p, ax) in enumerate(zip(supply_params, axes)):
        x = np.linspace(p["alpha"], p["alpha"] + 3*p["beta"], 400)
        z = (x - p["alpha"]) / p["beta"]
        pdf = (p["gamma"]/p["beta"]) * (z**(p["gamma"]-1)) * np.exp(-(z**p["gamma"]))

        ax.plot(x, pdf)
        ax.set_title(location_names[i])
        ax.grid(True)

    st.pyplot(fig)

# =============================================================
# TAB 2: MONTE CARLO
# =============================================================
with tab2:
    st.subheader("Monte Carlo Simulation")

    supply_bounds = [weibull_supply_bound(p) for p in supply_params]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, (p, ax) in enumerate(zip(supply_params, axes)):
        U = np.random.uniform(0, 1, n_simulations)
        samples = p["alpha"] + p["beta"] * ((-np.log(U)) ** (1 / p["gamma"]))

        ax.hist(samples, bins=40)
        ax.axvline(supply_bounds[i], linestyle='--')
        ax.set_title(location_names[i])

    st.pyplot(fig)

# =============================================================
# TAB 3: OPTIMIZATION (WITH ANIMATION)
# =============================================================
with tab3:
    st.subheader("Water Cycle Algorithm Optimization")

    cost_matrix = np.array([
        [10, 10, 20, 11],
        [12, 7, 9, 20],
        [10, 14, 16, 18]
    ])

    demand_bounds = [weibull_demand_bound(p) for p in demand_params]

    n_supply, n_demand = 3, 4
    n_vars = n_supply * n_demand

    def fitness(x):
        X = x.reshape(n_supply, n_demand)
        cost = np.sum(cost_matrix * X)
        penalty = 0

        for t in range(n_supply):
            if np.sum(X[t]) > supply_bounds[t]:
                penalty += 1e6

        for s in range(n_demand):
            if np.sum(X[:, s]) < demand_bounds[s]:
                penalty += 1e6

        return cost + penalty

    if st.button("🚀 Run Optimization"):

        population = np.random.uniform(0, max(supply_bounds), (50, n_vars))
        fitness_vals = np.array([fitness(ind) for ind in population])

        plot_placeholder = st.empty()
        best_history = []

        for i in range(iterations):
            idx = np.argmin(fitness_vals)
            best = population[idx]

            for j in range(len(population)):
                population[j] += np.random.rand(n_vars) * (best - population[j])

            fitness_vals = np.array([fitness(ind) for ind in population])
            best_history.append(np.min(fitness_vals))

            # LIVE PLOT (animation effect)
            if i % 20 == 0:
                fig = plt.figure()
                plt.plot(best_history)
                plt.title(f"Iteration {i}")
                plot_placeholder.pyplot(fig)
                time.sleep(0.05)

        st.success("Optimization Complete")

        best_idx = np.argmin(fitness_vals)
        st.session_state["optimal"] = population[best_idx].reshape(n_supply, n_demand)
        st.session_state["cost"] = np.sum(cost_matrix * st.session_state["optimal"])

# =============================================================
# TAB 4: RESULTS
# =============================================================
with tab4:
    st.subheader("Optimal Transportation Plan")

    if "optimal" in st.session_state:

        optimal = st.session_state["optimal"]

        df = pd.DataFrame(optimal, index=location_names, columns=dest_names)
        df["Supply Used"] = df.sum(axis=1)

        demand_met = df.sum(axis=0)

        st.dataframe(df.style.format("{:.2f}"))

        st.write("### Demand Met")
        st.write(demand_met)

        st.success(f"Minimum Cost: ₹ {st.session_state['cost']:.2f}")

        # VALIDATION
        valid_supply = all(df.iloc[i, :-1].sum() <= supply_bounds[i] for i in range(3))
        valid_demand = all(demand_met[i] >= demand_bounds[i] for i in range(4))

        if valid_supply:
            st.success("✔ Supply constraints satisfied")
        else:
            st.error("✖ Supply constraint violated")

        if valid_demand:
            st.success("✔ Demand constraints satisfied")
        else:
            st.error("✖ Demand constraint violated")

        # DOWNLOAD BUTTON
        csv = df.to_csv().encode('utf-8')
        st.download_button(
            "📥 Download Results",
            csv,
            "transportation_results.csv",
            "text/csv"
        )

    else:
        st.info("Run optimization first")