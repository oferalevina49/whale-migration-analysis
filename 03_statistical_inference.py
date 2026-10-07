import pandas as pd
import numpy as np
from scipy import stats


# ============================================
# LOAD DATA
# ============================================

whales = pd.read_csv(
    "data/processed/whales_clean.csv"
)

print("========== DATA LOADED ==========")

print("Dataset shape:")
print(whales.shape)


# ============================================
# 1. POINT ESTIMATE
# ============================================

print("\n========== POINT ESTIMATE ==========")

mean_latitude = whales["latitude"].mean()

print("Sample mean latitude:", mean_latitude)


# ============================================
# 2. 95% CONFIDENCE INTERVAL
# ============================================

print("\n========== 95% CONFIDENCE INTERVAL ==========")

latitude = whales["latitude"].dropna()

n = len(latitude)

mean = latitude.mean()

std = latitude.std()

standard_error = std / np.sqrt(n)

confidence_level = 0.95

alpha = 1 - confidence_level

t_critical = stats.t.ppf(
    1 - alpha / 2,
    df=n - 1
)

margin_of_error = (
    t_critical * standard_error
)

lower_limit = mean - margin_of_error

upper_limit = mean + margin_of_error

print("Sample size:", n)

print("Mean latitude:", mean)

print("Standard error:", standard_error)

print("Margin of error:", margin_of_error)

print("95% Confidence Interval:")
print(
    lower_limit,
    "to",
    upper_limit
)


# ============================================
# 3. HYPOTHESIS TEST
# ============================================

print("\n========== HYPOTHESIS TEST ==========")

humpback_latitude = whales[
    whales["species"] == "Humpback Whale"
]["latitude"].dropna()

sperm_latitude = whales[
    whales["species"] == "Sperm Whale"
]["latitude"].dropna()

print("Humpback mean latitude:")
print(humpback_latitude.mean())

print("\nSperm mean latitude:")
print(sperm_latitude.mean())


# Independent two-sample t-test
# Welch's t-test is used because
# the two groups may have different variances.

t_statistic, p_value = stats.ttest_ind(
    humpback_latitude,
    sperm_latitude,
    equal_var=False
)

print("\nT-statistic:", t_statistic)

print("P-value:", p_value)


alpha = 0.05

if p_value < alpha:
    print(
        "\nResult: Reject the null hypothesis."
    )
    print(
        "There is a statistically significant "
        "difference in mean latitude between "
        "the two species."
    )
else:
    print(
        "\nResult: Fail to reject the null hypothesis."
    )
    print(
        "There is not enough statistical evidence "
        "of a difference in mean latitude between "
        "the two species."
    )


# ============================================
# 4. ANOVA
# ============================================

print("\n========== ONE-WAY ANOVA ==========")

winter = whales[
    whales["season"] == "Winter"
]["latitude"].dropna()

spring = whales[
    whales["season"] == "Spring"
]["latitude"].dropna()

summer = whales[
    whales["season"] == "Summer"
]["latitude"].dropna()

autumn = whales[
    whales["season"] == "Autumn"
]["latitude"].dropna()


print("Mean latitude by season:")

print("Winter:", winter.mean())

print("Spring:", spring.mean())

print("Summer:", summer.mean())

print("Autumn:", autumn.mean())


f_statistic, anova_p_value = stats.f_oneway(
    winter,
    spring,
    summer,
    autumn
)

print("\nF-statistic:", f_statistic)

print("ANOVA p-value:", anova_p_value)


if anova_p_value < alpha:
    print(
        "\nResult: Reject the null hypothesis."
    )
    print(
        "At least one seasonal mean latitude "
        "is significantly different."
    )
else:
    print(
        "\nResult: Fail to reject the null hypothesis."
    )
    print(
        "There is not enough evidence to conclude "
        "that the seasonal mean latitudes differ."
    )


# ============================================
# FINAL SUMMARY
# ============================================

print("\n============================================")
print("STATISTICAL INFERENCE COMPLETED")
print("============================================")

print("\nMean latitude:", mean)

print(
    "95% Confidence Interval:",
    lower_limit,
    "to",
    upper_limit
)

print(
    "Species comparison p-value:",
    p_value
)

print(
    "ANOVA p-value:",
    anova_p_value
)