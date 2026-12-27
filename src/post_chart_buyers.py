"""Second chart: share of gold's quarterly moves explained, with and without buyers. Run: python src/post_chart_buyers.py (after stage13)"""
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
t = pd.read_csv("outputs/stage13/buyer_model.csv"); INK, MUT, GOLD, BLUE = "#1c1b18", "#66625a", "#b8860b", "#2a78d6"
fig, ax = plt.subplots(figsize=(8, 8), dpi=200); fig.subplots_adjust(left=.06, right=.96, top=.79, bottom=.235)
for i, r in t.iterrows():
    for dx, v, c, l in ((-.19, r.r2_rates_dollar, BLUE, "Yields and\nthe dollar"), (.19, r.r2_with_buyers, GOLD, "Plus who\nis buying")):
        ax.bar(i + dx, v, .35, color=c); ax.text(i + dx, v + .015, f"{v:.0%}", ha="center", fontsize=17, fontweight="bold", color=INK); ax.text(i + dx, -.02, l, ha="center", va="top", fontsize=12, color=MUT)
    ax.text(i, -.15, ["2011 to 2021", "2022 to 2026"][i], ha="center", va="top", fontsize=14, fontweight="bold", color=INK)
ax.set_ylim(0, .93); ax.set_xlim(-.5, 1.5); ax.axis("off"); ax.axhline(0, color=MUT, lw=1)
fig.text(.04, .93, "Who is buying now explains more than rates", fontsize=19, fontweight="bold", color=INK)
fig.text(.04, .845, "Share of gold's quarterly price moves explained, before and\nafter its rules changed", fontsize=12.5, color=MUT, linespacing=1.4)
b = t.iloc[1]; fig.text(.04, .025, f"Buyers: central banks, Western and Asian ETFs, bars and coins, jewellery. Adjusted for the number of variables, the last bar is {b.adjusted_r2:.0%}\n({int(b.quarters)} quarters). Moving together is not proof of cause. Data: World Gold Council, Metals Focus, FRED. Own calculations. Not advice.", fontsize=8.3, color=MUT, linespacing=1.4)
fig.savefig("outputs/post/who_is_buying.png", facecolor="white")
