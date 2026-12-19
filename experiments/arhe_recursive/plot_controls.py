"""Plot paired contrasts from summarize_controls.py."""
import json
import matplotlib.pyplot as plt
from pathlib import Path
d=json.loads(Path('controls.json').read_text())['diff']
fig,ax=plt.subplots(figsize=(10,3.6))
fig.subplots_adjust(left=.39,right=.76,bottom=.2,top=.82)
ax.axvline(0,ls='--',color='#8994aa')
names=['Fixed repeat vs first pass','16 vs 32 at equal crop count','16 vs fixed repeat','Independent repeat vs first pass','Independent vs joint recursion']
for i,(v,lo,hi) in enumerate(d.values()):
    c='#00796f' if lo>0 else '#b84925' if hi<0 else '#526980'
    ax.plot([lo,hi],[i,i],lw=3,c=c)
    ax.scatter(v,i,s=55,c=c)
    ax.text(1.04,i,f'{v:+.2f}   [{lo:.2f}, {hi:.2f}]',transform=ax.get_yaxis_transform(),va='center',color=c)
ax.set_yticks(range(5),names)
ax.set_ylim(4.5,-.5)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
ax.set_xlabel('Change in AUC@20 (points)')
fig.suptitle('ARHE   /   240 development pairs, paired 95% intervals',fontsize=15)
fig.savefig('controls.png',dpi=150)
