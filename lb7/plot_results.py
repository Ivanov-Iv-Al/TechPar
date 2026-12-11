import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt


df_omp = pd.read_csv("results_omp.csv")
df_mpi = pd.read_csv("results_mpi.csv")
df = pd.concat([df_omp, df_mpi], ignore_index=True)

schemes = ["row-bands", "blocks", "cache-blocks", "cache-blocks-row"]
labels_ru = {
    "row-bands": "Ленты по строкам",
    "blocks": "Блочное",
    "cache-blocks": "Кэш-блоки",
    "cache-blocks-row": "Кэш-блоки + построчно"
}
colors = {
    "row-bands": "#1f77b4",
    "blocks": "#ff7f0e",
    "cache-blocks": "#2ca02c",
    "cache-blocks-row": "#d62728"
}

df["speedup"] = 0.0
df["efficiency"] = 0.0

for tech in ["OpenMP", "MPI"]:
    for s in schemes:
        t1 = df[(df["tech"] == tech) & (df["scheme"] == s) & (df["threads"] == 1)]["time_geo"].values[0]
        mask = (df["tech"] == tech) & (df["scheme"] == s)
        df.loc[mask, "speedup"] = t1 / df.loc[mask, "time_geo"]
        df.loc[mask, "efficiency"] = df.loc[mask, "speedup"] / df.loc[mask, "threads"]

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
threads = [1, 2, 4, 8]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for idx, tech in enumerate(["OpenMP", "MPI"]):
    ax = axes[idx]
    for s in schemes:
        sub = df[(df["tech"] == tech) & (df["scheme"] == s)].sort_values("threads")
        ax.plot(sub["threads"], sub["time_geo"], marker="o", linewidth=2,
                color=colors[s], label=labels_ru[s])
    ax.set_title(f"Время выполнения ({tech})")
    ax.set_xlabel("Число потоков / процессов T")
    ax.set_xticks(threads)
    if idx == 0:
        ax.set_ylabel("Время, с (среднее геом.)")
    ax.legend()
plt.tight_layout()
plt.savefig("fig1_time_omp_vs_mpi.png", dpi=300)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for idx, tech in enumerate(["OpenMP", "MPI"]):
    ax = axes[idx]
    ax.plot(threads, threads, "k--", alpha=0.6, label="Идеальное S = T")
    for s in schemes:
        sub = df[(df["tech"] == tech) & (df["scheme"] == s)].sort_values("threads")
        ax.plot(sub["threads"], sub["speedup"], marker="s", linewidth=2,
                color=colors[s], label=labels_ru[s])
    ax.set_title(f"Ускорение S(T) ({tech})")
    ax.set_xlabel("Число потоков / процессов T")
    ax.set_xticks(threads)
    if idx == 0:
        ax.set_ylabel("Ускорение S(T) = t(1)/t(T)")
    ax.legend()
plt.tight_layout()
plt.savefig("fig2_speedup_omp_vs_mpi.png", dpi=300)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for idx, tech in enumerate(["OpenMP", "MPI"]):
    ax = axes[idx]
    ax.axhline(1.0, color="k", linestyle="--", alpha=0.5)
    for s in schemes:
        sub = df[(df["tech"] == tech) & (df["scheme"] == s)].sort_values("threads")
        ax.plot(sub["threads"], sub["efficiency"], marker="^", linewidth=2,
                color=colors[s], label=labels_ru[s])
    ax.set_title(f"Эффективность E(T) ({tech})")
    ax.set_xlabel("Число потоков / процессов T")
    ax.set_xticks(threads)
    ax.set_ylim(0, 1.15)
    if idx == 0:
        ax.set_ylabel("Эффективность E(T) = S(T)/T")
    ax.legend()
plt.tight_layout()
plt.savefig("fig3_efficiency_omp_vs_mpi.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(schemes))
width = 0.36
t8_omp = [df[(df["tech"] == "OpenMP") & (df["scheme"] == s) & (df["threads"] == 8)]["time_geo"].values[0] for s in schemes]
t8_mpi = [df[(df["tech"] == "MPI") & (df["scheme"] == s) & (df["threads"] == 8)]["time_geo"].values[0] for s in schemes]

rects1 = ax.bar(x - width/2, t8_omp, width, label="OpenMP (8 потоков)", color="#2b5c8f")
rects2 = ax.bar(x + width/2, t8_mpi, width, label="MPI (8 процессов)", color="#d95f02")

ax.set_ylabel("Время выполнения, с")
ax.set_title("Сравнение времени выполнения OpenMP и MPI при T = P = 8")
ax.set_xticks(x)
ax.set_xticklabels([labels_ru[s] for s in schemes])
ax.legend()
ax.bar_label(rects1, fmt="%.3f", padding=3, fontsize=8)
ax.bar_label(rects2, fmt="%.3f", padding=3, fontsize=8)
plt.tight_layout()
plt.savefig("fig4_comparison_t8.png", dpi=300)
plt.close()

mem_rows = []
for T in threads:
    rss_mpi = df[(df["tech"] == "MPI") & (df["scheme"] == "cache-blocks-row") & (df["threads"] == T)]["rss_mb"].values[0]
    rss_omp = df[(df["tech"] == "OpenMP") & (df["scheme"] == "cache-blocks-row") & (df["threads"] == T)]["rss_mb"].values[0]
    pct_omp = (rss_omp / rss_mpi) * 100.0
    mem_rows.append({"T": T, "MPI_MB": rss_mpi, "OMP_MB": rss_omp, "OMP_PCT": pct_omp})
df_mem = pd.DataFrame(mem_rows)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
x = np.arange(len(threads))
b1 = ax1.bar(x - width/2, df_mem["MPI_MB"], width, label="MPI (100% база)", color="#d95f02")
b2 = ax1.bar(x + width/2, df_mem["OMP_MB"], width, label="OpenMP", color="#2b5c8f")
ax1.set_title("Пиковое потребление памяти (RSS, МБ)")
ax1.set_xlabel("Число потоков / процессов T")
ax1.set_ylabel("Суммарный RSS, МБ")
ax1.set_xticks(x)
ax1.set_xticklabels(threads)
ax1.legend()
ax1.bar_label(b1, fmt="%.0f", padding=3, fontsize=8)
ax1.bar_label(b2, fmt="%.0f", padding=3, fontsize=8)

b3 = ax2.bar(x, df_mem["OMP_PCT"], width=0.45, color="#2ca02c")
ax2.axhline(100, color="#d95f02", linestyle="--", label="База MPI (100%)")
ax2.set_title("Потребление памяти OpenMP в % от MPI")
ax2.set_xlabel("Число потоков / процессов T")
ax2.set_ylabel("Доля памяти OpenMP, %")
ax2.set_xticks(x)
ax2.set_xticklabels(threads)
ax2.set_ylim(0, 115)
ax2.legend()
ax2.bar_label(b3, fmt="%.1f%%", padding=3, fontsize=9)

plt.tight_layout()
plt.savefig("fig5_memory_usage.png", dpi=300)
plt.close()

print("Сводная таблица производительности ===")
print(df.to_string(index=False))
print("\nСводная таблица потребления памяти (кэш-блочная схема)")
print(df_mem.to_string(index=False))
