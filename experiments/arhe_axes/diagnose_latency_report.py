from pathlib import Path
import json
p=Path('diag')
m=json.loads((p/'latency.json').read_text())
doc=Path('DIAGNOSIS.md')
header='## 同机 CPU 延迟'
base=doc.read_text(encoding='utf-8-sig').split(header)[0].rstrip()
lines=[header,'','![局部几何与 Fine 分段耗时](diag/latency.png)','',
       '3090-3 主机 CPU，单进程、两 Torch 线程、批量四对。首批预热后计 12 批共 48 对，报告批耗时除以四的中位数。粗阶段含本评估适配器的查询和标注准备。Fine 阶段含原适配器的完整网络前向，可能重复提取特征。计时不含磁盘读取、姿态评分或 Fine 前的 RGB 整理。各段中位数可与逐批总和中位数有差异。',
       '', '|方案|粗阶段及查询准备|局部几何|Fine 适配器|总计 ms/对|','|---|---:|---:|---:|---:|']
for k,t in [('direct','ETO + Fine'),('211','211 + Fine'),('222','222 无 Fine')]:
    lines.append('|'+t+'|'+'|'.join(f'{m[k][x]:.0f}' for x in ['coarse','local','fine','total'])+'|')
lines+=['', '下一轮效率对照以 GPU 批量裁剪和相关性、同一批次与同一特征复用策略为准。全量递归存在跨层依赖，也增加每层局部输入数。去掉 Fine 的 222 仍需承担 42 个窗口的计算。']
doc.write_text(base+'\n\n'+'\n'.join(lines)+'\n',encoding='utf8')
