import csv,json,hashlib
from collections import Counter
from pathlib import Path
source=Path(__file__).resolve().parent
root=source.parents[1]
r=root/'results/details'
for p,h in json.loads((r/'sha256.json').read_bytes()).items():assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h
def read(f):
 with (r/f).open(encoding='utf8') as t:return list(csv.DictReader(t))
s=read('../summary.csv')
v=read('verified.csv')
print([[sum(x['label']==str(i) and x['split']==part for x in v) for part in ('train','val','test')] for i in range(12)])
print('mapped',sum(x['split']=='test' and not x['group'].startswith('unknown:') for x in v))
ds=[0,.2,.4,.6,.8]
pairs=[]
for d in ds:
 q=[x for x in s if x['subset']=='all' and float(x['density'])==d]
 print(d,round(float(q[0]['flagged_fraction'])*3730),[(round(float(x['accuracy'])*100,2),round(float(x['macro_f1'])*100,2)) for x in q])
 for arm in ['baseline','fog']:
  a,b=[{x['path']:x for x in read(f'controlled/predictions_{d}_{m}.csv') if x['arm']==arm} for m in [False,True]]
  assert a.keys()==b.keys()
  z=Counter((a[p]['pred']==a[p]['true'],b[p]['pred']==b[p]['true']) for p in a)
  pairs.append([d,arm,z[False,True],z[True,False]])
  if d==.8:print(arm,Counter(x['pred'] for x in a.values()).most_common(3),Counter(x['true'] for x in b.values() if x['pred']!=x['true']))
print(pairs)
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'lines.linewidth':1.4})
def save(name):
 plt.savefig(source/(name+'.pdf'),bbox_inches='tight',pad_inches=.03)
 
 plt.close()
colors=['#253c60','#007e77','#b4501c','#85478c']
fig,ax=plt.subplots(1,2,figsize=(4.25,2.08),layout='constrained')
for i,arm in enumerate(['baseline','fog']):
 logs=read(arm+'_history.csv')
 print(arm,max(logs,key=lambda x:float(x['val_macro_f1'])))
 for j,key in enumerate(['train_loss','val_macro_f1']):
  vals=[float(x[key])*(100 if j else 1) for x in logs]
  ax[j].plot(range(1,9),vals,['o-','s--'][i],color=colors[i],ms=3,label=['Baseline','Fog-trained'][i])
  if j:ax[j].scatter(vals.index(max(vals))+1,max(vals),s=58,facecolors='none',edgecolors=colors[i])
for j,x in enumerate(ax):
 x.set(xticks=[1,3,5,7,8],xlabel='Epoch',title=['Training loss','Validation macro-F1 (%)'][j])
 x.grid(axis='y',alpha=.24)
ax[0].legend(frameon=False,fontsize=7)
save('training')
fig,ax=plt.subplots(figsize=(3.48,2.25),layout='constrained')
for i in [0,2,1,3]:
 arm,auto=[('baseline','False'),('fog','False'),('baseline','True'),('fog','True')][i]
 vals=[3730-int(x['correct']) for x in s if x['arm']==arm and x['auto']==auto and x['subset']=='all']
 ax.plot(ds,vals,['o-','s-','^--','D--'][i],color=colors[i],ms=3,label=['Baseline','Fog-trained','Baseline + R','Fog-trained + R'][i])
ax.set(yscale='log',xticks=ds,xlabel='Simulated fog density',ylabel='Errors (log scale)',ylim=(10,4000))
ax.grid(axis='y',alpha=.25)
ax.legend(frameon=False,fontsize=7,loc='upper left')
save('errors')
with open(r/'paired.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['density','arm','corrected','introduced']);w.writerows(pairs)
fig,ax=plt.subplots(figsize=(3.45,2.1),layout='constrained')
for j,arm in enumerate(['baseline','fog']):
 a=[v for v in pairs if v[1]==arm]
 print('Net change',arm,[x-y for d,m,x,y in a])
a=[v for v in pairs if v[1]=='fog']
ax.barh(range(5),[x for d,m,x,y in a],color=colors[1],height=.55,label='Corrected')
ax.barh(range(5),[-y for d,m,x,y in a],color=colors[2],height=.55,label='Introduced')
for k,(d,m,x,y) in enumerate(a):
 ax.text(x+1,k,str(x),va='center',fontsize=7)
 ax.text(-y-1,k,str(y),va='center',ha='right',fontsize=7)
ax.set(yticks=range(5),yticklabels=ds,ylabel='Fog density',xlim=(-29,72),xticks=[],ylim=(4.6,-.6))
ax.axvline(0,c='#172638',lw=.7)
ax.spines['bottom'].set_visible(False)
ax.spines['left'].set_visible(False)
ax.tick_params(length=0)
ax.legend(frameon=False,fontsize=7,loc='upper right')
save('transitions')
