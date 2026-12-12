import re, statistics as st
RE = re.compile(r"\[Round\s+(\d+)\].*?train_acc=([\d.]+)%.*?test_acc=([\d.]+)%")
def parse(p):
    d={}
    for line in open(p, errors="ignore"):
        m=RE.search(line)
        if m: d[int(m.group(1))]=(float(m.group(2)), float(m.group(3)))
    return d
a=parse("/tmp/unif_le5_80.log"); b=parse("/tmp/unif_le10.log")
print(" 区间      LE=5    LE=10   差")
for lo in range(1,31,10):
    hi=min(lo+9,30)
    x=[a[i][1] for i in range(lo,hi+1) if i in a]; y=[b[i][1] for i in range(lo,hi+1) if i in b]
    if x and y: print(f" R{lo:02d}-{hi:02d}   {st.mean(x):6.2f}  {st.mean(y):6.2f}  {st.mean(y)-st.mean(x):+.2f}")
print(f"\n单轮 R30: LE=5 {a.get(30,('',''))[1]:.2f}  LE=10 {b.get(30,('',''))[1]:.2f}")
print("训练acc(R21-30): LE=5 %.2f  LE=10 %.2f" % (st.mean([a[i][0] for i in range(21,31)]), st.mean([b[i][0] for i in range(21,31)])))
print("\nLE=10 逐轮(21-30):", [round(b[i][1],1) for i in range(21,31) if i in b])
print("LE=5  逐轮(21-30):", [round(a[i][1],1) for i in range(21,31) if i in a])
