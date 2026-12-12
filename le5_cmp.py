import re, statistics as st
RE = re.compile(r"\[Round\s+(\d+)\].*?train_acc=([\d.]+)%.*?test_acc=([\d.]+)%")
def parse(p):
    d={}
    for line in open(p, errors="ignore"):
        m=RE.search(line)
        if m: d[int(m.group(1))]=(float(m.group(2)), float(m.group(3)))
    return d
u=parse("/tmp/unif_le5_long.log"); c=parse("/tmp/craft_le5.log")
print(" 区间    uniform  CRAFT   领先")
for lo in range(1,26,5):
    hi=min(lo+4,25)
    a=[u[i][1] for i in range(lo,hi+1) if i in u]; b=[c[i][1] for i in range(lo,hi+1) if i in c]
    if a and b: print(f" R{lo:02d}-{hi:02d}   {st.mean(a):6.2f}  {st.mean(b):6.2f}  {st.mean(b)-st.mean(a):+.2f}")
d=[c[i][1]-u[i][1] for i in sorted(u) if i in c]
print(f"\n配对差: CRAFT 领先 {sum(1 for x in d if x>0)}/{len(d)} 轮, 均值 {st.mean(d):+.2f}")
print("训练准确率(R21-25): uniform %.2f  craft %.2f" % (st.mean([u[i][0] for i in range(21,26)]), st.mean([c[i][0] for i in range(21,26)])))
print("最佳: uniform %.2f (R%d)  craft %.2f (R%d)" % (max(u[i][1] for i in u), max(u,key=lambda i:u[i][1]), max(c[i][1] for i in c), max(c,key=lambda i:c[i][1])))
