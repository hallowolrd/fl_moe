import re, statistics as st
RE = re.compile(r"\[ACRAFT\]\s+R(\d+).*?conflict\s+([\d.]+)\(severe\s+([\d.]+)\)->([\d.]+).*?cos_vs_avg=(-?[\d.]+).*?\|dE\|=([\d.eE+-]+)\s+\|dN\|=([\d.eE+-]+)")
rows = []
for line in open("/tmp/r100_craft01.log", errors="ignore"):
    m = RE.search(line)
    if m:
        rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3)),
                     float(m.group(5)), float(m.group(6)), float(m.group(7))))
print("解析轮数:", len(rows))
print()
print(" 区间     冲突率   严重冲突   cos_vs_avg   |dE|     |dN|")
for lo in range(1, 101, 10):
    ch = [r for r in rows if lo <= r[0] < lo+10]
    if not ch: continue
    print(f" R{lo:02d}-{lo+9:03d}  {st.mean([r[1] for r in ch]):.3f}   "
          f"{st.mean([r[2] for r in ch]):.3f}     {st.mean([r[3] for r in ch]):.3f}     "
          f"{st.mean([r[4] for r in ch]):.2e}  {st.mean([r[5] for r in ch]):.2e}")
print()
print("首轮 vs 末轮: 冲突率 %.3f -> %.3f, cos %.3f -> %.3f" % (rows[1][1], rows[-1][1], rows[1][3], rows[-1][3]))
