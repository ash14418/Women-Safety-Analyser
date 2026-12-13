import pandas as pd
import matplotlib.pyplot as plt

d = pd.read_csv("data/processed/state_overview_2022_24_rates.csv")

# Pick ONE measure. Option A is the NCRB published rate, which uses current population.
col = "crime_rate_2024_per_lakh_women"   # Option A (recommended)
# col = "cases_2024_rate"                # Option B: uses Census 2011 women, so it runs higher

top = d.nlargest(10, col).sort_values(col)
ax = top.plot(x="state_ut", y=col, kind="barh", legend=False, color="#2f6b2f", figsize=(7, 5))
ax.bar_label(ax.containers[0], fmt="%.1f")
plt.title("Top 10 States / UTs by Crime Rate (2024)")
plt.xlabel("Reported cases per lakh women (NCRB)")   # use "(Census 2011 women)" for Option B
plt.ylabel("")
plt.tight_layout()
plt.savefig("figures/poster_top10_2024.png", dpi=300)
print(top[["state_ut", col]])