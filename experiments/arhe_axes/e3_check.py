from pathlib import Path
import csv
from collections import Counter
ref={}
for f in Path().glob('more_*.csv'):
 for i,k,*row in csv.reader(f.open()):ref[i,k]=row
counts=Counter()
for f in Path('e3').glob('s*.csv'):
 s=f.stem[1:3]
 rows=list(csv.reader(f.open()))
 assert len(rows)==60
 for i,k,*v in rows:
  if k=='111': assert v==ref[i,'mix'+s+'_8'],(f,i,v)
 counts[s]+=1
print(counts)
