import re, statistics as st
RE = re.compile(r"\[Round\s+(\d+)\].*?train_loss=([\d.]+).*?train_acc=([\d.]+)%.*?test_acc=([\d.]+)%")
def parse(p):
    d = {}
    for line in open(p, errors="ignore"):
        m = RE.search(line)
        if m: d[int(m.group(1))] = (float(m.group(3)), float(m.group(4)))
    return d
u = parse("/tmp/r100_uniform.log"); c = parse("/tmp/r100_craft01.log")
print("轮数 uniform", len(u), "craft", len(c))
print("R100: uniform test=%.2f train=%.2f | craft test=%.2f train=%.2f" % (u[100][1],u[100][0],c[100][1],c[100][0]))
print("R1  : uniform test=%.2f | craft test=%.2f" % (u[1][1], c[1][1]))
for name, lo in (("R1-10",1),("R41-50",41),("R51-60",51),("R81-90",81),("R91-100",91)):
    hi = lo+9
    du=[c[i][1]-u[i][1] for i in range(lo,hi+1) if i in u and i in c]
    print(f"  {name}: CRAFT-uniform 平均 {st.mean(du):+.2f}  (uniform {st.mean([u[i][1] for i in range(lo,hi+1)]):.2f} / craft {st.mean([c[i][1] for i in range(lo,hi+1)]):.2f})")
d=[c[i][1]-u[i][1] for i in sorted(u) if i in c]
print("全 100 轮配对差: CRAFT 领先 %d 轮, 平均 %+.2f, 最后20轮 %+.2f" % (sum(1 for x in d if x>0), st.mean(d), st.mean(d[-20:])))
print("测试最高: uniform %.2f (R%d) | craft %.2f (R%d)" % (max(u[i][1] for i in u), max(u, key=lambda i:u[i][1]), max(c[i][1] for i in c), max(c, key=lambda i:c[i][1])))
