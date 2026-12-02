# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import bootstrap

data = np.array([
    12, 15, 18, 21, 24,
    25, 29, 30, 33, 35
])

observed_mean = np.mean(data)

print(f"Sample size: {len(data)}")
print(f"Observed mean: {observed_mean}")


# %%
rng = np.random.default_rng(42)

bootstrap_sample = rng.choice(
    data,
    size=len(data),
    replace=True
)

print("Original sample:", data)
print("Bootstrap sample:", bootstrap_sample)
print("Bootstrap mean:", np.mean(bootstrap_sample))


# %%
rng = np.random.default_rng(42)

n_resamples = 10000
bootstrap_means = np.empty(n_resamples)

for i in range(n_resamples):

    sample = rng.choice(
        data,
        size=len(data),
        replace=True
    )

    bootstrap_means[i] = np.mean(sample)

print(bootstrap_means[:10])



# %%
confidence_level = 0.95

alpha = 1 - confidence_level

lower, upper = np.quantile(
    bootstrap_means,
    [alpha / 2, 1 - alpha / 2]
)

print(f"Observed mean: {observed_mean:.2f}")
print(f"95% Bootstrap CI: ({lower:.2f}, {upper:.2f})")


# %%
fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    bootstrap_means,
    bins=35,
    color="steelblue",
    edgecolor="white"
)

ax.axvline(
    observed_mean,
    color="black",
    linestyle="--",
    label="Observed mean"
)

ax.axvspan(
    lower, upper,
    color="steelblue",
    alpha=0.15,
    label="95% Confidence Interval"
)

ax.axvline(lower, color="red", linestyle="--")
ax.axvline(upper, color="red", linestyle="--")

ax.set(
    title="Bootstrap Distribution of the Sample Mean",
    xlabel="Bootstrap Sample Mean",
    ylabel="Frequency"
)

ax.legend()
plt.show()


# %%
scipy_result = bootstrap(
    (data,),
    np.mean,
    n_resamples=10000,
    confidence_level=0.95,
    method="percentile",
    rng=np.random.default_rng(42)
)

print("Manual bootstrap:")
print(lower, upper)

print("\nSciPy bootstrap:")
print(scipy_result.confidence_interval)

print("\nDo the intervals match?")
print(
    np.allclose(
        [lower, upper],
        [
            scipy_result.confidence_interval.low,
            scipy_result.confidence_interval.high
        ]
    )
)



# %%
def bootstrap_interval(
    data,
    statistic=np.mean,
    n_resamples=10000,
    confidence_level=0.95,
    seed=None
):
    """
    Calculate a percentile bootstrap confidence interval.

    Parameters
    data : array-like
        Original sample of observations.
    statistic : callable
        Statistic to calculate for each bootstrap sample.
    n_resamples : int
        Number of bootstrap samples to generate.
    confidence_level : float
        Desired confidence level.
    seed : int or None
        Random seed for reproducibility.

    Returns
    dict
        Observed statistic, bootstrap distribution,
        standard error, and confidence interval.
    """

    data = np.asarray(data)

    if data.ndim != 1 or len(data) < 2:
        raise ValueError("Data must be a one-dimensional sample with at least two observations.")

    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    if n_resamples < 2:
        raise ValueError("At least two resamples are required.")

    rng = np.random.default_rng(seed)

    observed = statistic(data)

    distribution = np.empty(n_resamples)

    for i in range(n_resamples):

        sample = rng.choice(
            data,
            size=len(data),
            replace=True
        )

        distribution[i] = statistic(sample)

    alpha = 1 - confidence_level

    lower, upper = np.quantile(
        distribution,
        [alpha / 2, 1 - alpha / 2]
    )

    return {
        "observed_statistic": observed,
        "bootstrap_distribution": distribution,
        "standard_error": np.std(distribution, ddof=1),
        "confidence_level": confidence_level,
        "confidence_interval": (lower, upper),
        "n_resamples": n_resamples
    }




# %%
result = bootstrap_interval(
    data,
    statistic=np.mean,
    n_resamples=10000,
    confidence_level=0.95,
    seed=42
)

print("Observed statistic:", result["observed_statistic"])
print("Standard error:", result["standard_error"])
print("Confidence interval:", result["confidence_interval"])


# %%
statistics = {
    "Mean": np.mean,
    "Median": np.median,
    "Standard Deviation": lambda x: np.std(x, ddof=1),
    "Variance": lambda x: np.var(x, ddof=1),
    "Range": np.ptp
}

results = []

for name, stat in statistics.items():

    result = bootstrap_interval(
        data,
        statistic=stat,
        seed=42
    )

    lower, upper = result["confidence_interval"]

    results.append({
        "Statistic": name,
        "Observed": result["observed_statistic"],
        "Standard Error": result["standard_error"],
        "Lower CI": lower,
        "Upper CI": upper
    })

comparison = pd.DataFrame(results)

print(comparison.round(3))


# %%
validation_results = []

for name, stat in statistics.items():

    manual = bootstrap_interval(
        data,
        statistic=stat,
        n_resamples=10000,
        confidence_level=0.95,
        seed=42
    )

    scipy_result = bootstrap(
        (data,),
        stat,
        n_resamples=10000,
        confidence_level=0.95,
        method="percentile",
        vectorized=False,
        rng=np.random.default_rng(42)
    )

    scipy_ci = (
        scipy_result.confidence_interval.low,
        scipy_result.confidence_interval.high
    )

    validation_results.append({
        "Statistic": name,
        "Manual Lower": manual["confidence_interval"][0],
        "SciPy Lower": scipy_ci[0],
        "Manual Upper": manual["confidence_interval"][1],
        "SciPy Upper": scipy_ci[1],
        "CI Matches": np.allclose(
            manual["confidence_interval"],
            scipy_ci
        ),
        "Distribution Matches": np.allclose(
            manual["bootstrap_distribution"],
            scipy_result.bootstrap_distribution
        )
    })

validation = pd.DataFrame(validation_results)

print(validation.round(4).to_string(index=False))


#%%
def plot_bootstrap(result, statistic_name="Statistic", bins=35):
    """
    Visualize a bootstrap distribution and confidence interval.
    """

    distribution = result["bootstrap_distribution"]
    observed = result["observed_statistic"]
    lower, upper = result["confidence_interval"]
    level = result["confidence_level"] * 100

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        distribution,
        bins=bins,
        color="steelblue",
        edgecolor="white",
        alpha=0.85
    )

    ax.axvspan(
        lower, upper,
        color="steelblue",
        alpha=0.15
    )

    ax.axvline(
        observed,
        color="black",
        linestyle="--",
        label=f"Observed: {observed:.2f}"
    )

    ax.axvline(
        lower,
        color="firebrick",
        linestyle="--",
        label=f"Lower bound: {lower:.2f}"
    )

    ax.axvline(
        upper,
        color="firebrick",
        linestyle="--",
        label=f"Upper bound: {upper:.2f}"
    )

    ax.set(
        title=f"Bootstrap Distribution of {statistic_name}",
        xlabel=f"Bootstrap {statistic_name}",
        ylabel="Frequency"
    )

    ax.text(
        0.02, 0.95,
        f"{level:g}% CI: ({lower:.2f}, {upper:.2f})",
        transform=ax.transAxes,
        verticalalignment="top"
    )

    ax.legend(loc="upper right")

    fig.tight_layout()

    return ax


# %%
mean_result = bootstrap_interval(
    data,
    statistic=np.mean,
    seed=42
)

plot_bootstrap(mean_result, "Mean")
plt.show()


# %%
import moderndive as md
import polars as pl
from moderndive import specify, get_confidence_interval

df = pl.DataFrame({"value": data})

md_distribution = (
    specify(df, response="value")
    .generate(
        reps=10000,
        type="bootstrap",
        seed=42
    )
    .calculate(stat="mean")
)

md_interval = get_confidence_interval(
    md_distribution,
    level=0.95,
    type="percentile"
)

print(md_interval)

# %%
from moderndive import visualize

md_fig = visualize(md_distribution, shade_ci=md_interval)

md_fig.figure.write_html(
    "moderndive_bootstrap.html",
    auto_open=True
)


# %%
from datascience import Table, percentile

table = Table().with_column("value", data)

np.random.seed(42)

ds_distribution = np.empty(10000)

for i in range(10000):

    sample = table.sample(with_replacement=True)

    ds_distribution[i] = np.mean(
        sample.column("value")
    )

ds_lower = percentile(2.5, ds_distribution)
ds_upper = percentile(97.5, ds_distribution)

print(f"95% CI: ({ds_lower:.4f}, {ds_upper:.4f})")