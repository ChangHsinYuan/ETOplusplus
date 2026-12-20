from pathlib import Path
import json
p=Path('E4.md')
old=p.read_text(encoding='utf-8-sig')
body=old.split('## 本轮结果')[0].rstrip()
suffix='## 路由接 Fine 的补充'
appendix=old[old.index(suffix):] if suffix in old else ''
fine=json.loads(Path('e4/fine.json').read_text())
route=json.loads(Path('e4/route.json').read_text())
lines=['## 本轮结果','', '![对照图](E4.png)', '', '|完整系统|AUC@5|@10|@20|1 px 内 %|相对同 Fine 设置的自训基线差值与 95% 配对区间|','|---|---:|---:|---:|---:|---|']
for k,label in [('DirectCoarse','自训 ETO，无 Fine'),('211','211 无 Fine'),('222','222 无 Fine'),('DirectFine','自训 ETO + Fine'),('211Fine','211 + Fine'),('222Fine','222 + Fine'),('learned8Fine','8 窗路由 + Fine'),('learned22Fine','22 窗路由 + Fine')]:
    if k not in fine['metrics']:continue
    m=fine['metrics'][k]
    d=(fine['paired_vs_coarse'] if k in ('211','222') else fine['paired_vs_direct']).get(k)
    lines.append('|'+label+'|'+'|'.join(f'{v:.2f}' for v in [*m['auc'],m['p1']])+'|'+(f'{d[0]:+.2f} [{d[1]:.2f}, {d[2]:.2f}]' if d else '基准')+'|')
lines+=['','|离线路由，无 Fine|实际窗口/根块|AUC@20|1 px 内 %|','|---|---:|---:|---:|']
for k,row in route['metrics'].items():
    lines.append(f"|{k}|{row['calls']:.2f}|{row['auc'][2]:.2f}|{row['p1']:.2f}|")
lines+=['','[完整 Fine 指标](e4/fine.json) · [路由逐种子指标与配对区间](e4/route.json)','','## 判断','','211 + Fine 在统一口径下超过自训 ETO + Fine。无 Fine 的 222 相对自训 ETO 无 Fine 高 23.89 点，相对自训 ETO + Fine 低 2.45 点。 222 相对 211 的更新深度消融，无 Fine 时提高 3.16 点，95% 区间 [1.54, 4.80]。接 Fine 后差值为 -0.69 点，区间 [-1.66, 0.31]。8 窗学习路由比严格次数匹配的随机策略高 2.27 点，配对区间 [0.67, 3.77]。22 窗高 0.88 点，区间 [-0.14, 1.86]。学习路由的误差距离 Oracle 仍有差距。当前开发集已多次用于选型，留出独立场景后再冻结结论。']
if 'learned22Fine' in fine['metrics']:
    d=fine['paired_vs_direct']['learned22Fine-vs-211Fine']
    lines+=['',f'22 窗学习路由接 Fine 与固定 211 + Fine 的配对差值为 {d[0]:+.2f}，区间 [{d[1]:.2f}, {d[2]:.2f}]。']
p.write_text(body+'\n\n'+'\n'.join(lines)+'\n'+('\n'+appendix if appendix else ''),encoding='utf8')
