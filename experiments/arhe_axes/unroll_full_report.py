from pathlib import Path
import json, numpy as np
p=Path('RETRAIN.md')
base=p.read_text(encoding='utf-8-sig').split('## 阶段 2 三种子结果')[0].rstrip()
r=Path('unroll_full')
s=json.loads((r/'summary.json').read_text())
lines=['## 阶段 2 三种子结果','','![训练曲线及对照](unroll_full/training.png)','','|开发集方案|无 Fine AUC@20|同 Fine AUC@20|','|---|---:|---:|']
for label,k,v in [('旧 211','old','old'),('冻结窗口','fixed8','fixedFine'),('在线重裁','online8','onlineFine')]:
    lines.append(f"|{label}|{np.mean(s['geometry']['by_seed'][k]):.2f}|{np.mean(s['fine']['by_seed'][v]):.2f}|")
for mode,k,lab in [('geometry','online8-fixed8','无 Fine'),('fine','onlineFine-fixedFine','同 Fine')]:
    v,l,u=s[mode]['paired'][k]
    lines.append(f'\n{lab}时在线减冻结为 {v:+.2f}，95% 配对区间 [{l:.2f}, {u:.2f}]。')
if (r/'resolution.json').exists():
    z=json.loads((r/'resolution.json').read_text())
    lines+=['','## 阶段 3 分辨率筛查','','![原图和半分辨率对比](unroll_full/resolution.png)','','固定初始粗 H、查询点和坐标系统。只把局部估计器取样的图像宽、高各减半。以下均无 Fine。','', '|方案|原分辨率|半分辨率|差值与 95% 配对区间|','|---|---:|---:|---|']
    for k,name in [('old','旧 211'),('fixed8','冻结窗口'),('online8','在线重裁')]:
        row=z[k]
        d,l,h=row['delta']
        lines.append(f"|{name}|{row['full']:.2f}|{row['half']:.2f}|{d:+.2f} [{l:.2f}, {h:.2f}]|")
p.write_text(base+'\n\n'+'\n'.join(lines)+'\n',encoding='utf8')
