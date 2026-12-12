import re, statistics as st
RE = re.compile(r"\[Round\s+(\d+)\].*?train_acc=([\d.]+)%.*?test_acc=([\d.]+)%")
def parse(p):
    d={}
    for line in open(p, errors="ignore"):
        m=RE.search(line)
        if m: d[int(m.group(1))]=(float(m.group(2)), float(m.group(3)))
    return d
base=parse("/tmp/unif_le5_80.log"); dr=parse("/tmp/unif_drop.log")
print(" 区间      uniform  dropout  差")
for lo in range(1,41,10):
    hi=min(lo+9,40)
    a=[base[i][1] for i in range(lo,hi+1) if i in base]; b=[dr[i][1] for i in range(lo,hi+1) if i in dr]
    if a and b: print(f" R{lo:02d}-{hi:02d}   {st.mean(a):6.2f}  {st.mean(b):6.2f}  {st.mean(b)-st.mean(a):+.2f}")
d=[dr[i][1]-base[i][1] for i in sorted(dr) if i in base]
print(f"\n配对差均值 {st.mean(d):+.2f}, dropout 领先 {sum(1 for x in d if x>0)}/{len(d)} 轮")
print("前40轮最佳: uniform %.2f  dropout %.2f" % (max(base[i][1] for i in range(1,41) if i in base), max(dr[i][1] for i in dr)))
print("训练acc(R31-40): uniform %.2f  dropout %.2f" % (st.mean([base[i][0] for i in range(31,41) if i in base]), st.mean([dr[i][0] for i in range(31,41) if i in dr])))
