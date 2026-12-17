"""Render report figures from recorded results; never train or tune a model."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
models=['SVM','LSTM','LSTM + Attention','Joint (shared)','Joint (not shared)','PhoBERT','BamiBERT']
aspects=['Battery','Camera','Design','Features','General','Performance','Price','Screen','Ser&Acc','Storage']
support=[1009,584,396,708,1376,1166,568,269,592,27]
# Rounded cell values transcribed from the verified report's existing Figure 2.
values=np.array([[71,65,52,66,68,69,60,51,66,24],[74,73,61,64,75,69,63,57,68,0],[77,76,63,64,76,73,67,58,66,0],[80,77,65,69,75,70,72,63,70,46],[79,76,66,68,76,74,71,67,73,47],[83,71,52,72,80,75,74,20,74,0],[84,79,70,67,82,76,76,29,71,0]])
fig,ax=plt.subplots(figsize=(11.3,5.3))
im=ax.imshow(values,cmap='Blues',vmin=0,vmax=100,aspect='auto')
ax.set_xticks(np.arange(10),[f'{a}\n({n:,})' for a,n in zip(aspects,support)],rotation=43,ha='right',rotation_mode='anchor',fontsize=10)
ax.set_yticks(np.arange(7),models,fontsize=10)
ax.tick_params(axis='both',length=0,pad=8)
for i in range(7):
 for j in range(10):ax.text(j,i,str(values[i,j]),ha='center',va='center',fontsize=10,color='white' if values[i,j]>=58 else '#17334d')
for s in ax.spines.values():s.set_visible(False)
fig.colorbar(im,ax=ax,fraction=.025,pad=.025,label='Pair F1 (%)')
fig.subplots_adjust(left=.18,right=.92,bottom=.30,top=.98)
fig.savefig(ROOT/'assets/per_aspect_pair.pdf',bbox_inches='tight')
fig.savefig(ROOT/'assets/per_aspect_pair.png',dpi=220,bbox_inches='tight');plt.close(fig)
with (ROOT/'per_aspect_chart_values.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model',*aspects]);w.writerows([[m,*v] for m,v in zip(models,values)])
rows=list(csv.DictReader((ROOT/'group_metrics.csv').open()))
ids=['svm','lstm_raw','lstm_attention','joint_model_share','joint_model_w_o_share','phobert','bamibert']
lookup={(r['model_id'],r['group']):float(r['pair_micro_f1_pct']) for r in rows}
fig,ax=plt.subplots(figsize=(10.5,4.4))
x=np.arange(7);width=.25
for offset,group,color,label in [(-1,'A','#31688e','A: one aspect'),(0,'B','#35a779','B: several, same polarity'),(1,'C','#d78b33','C: several, mixed polarity')]:
 v=[lookup[(m,group)] for m in ids]
 bars=ax.bar(x+offset*width,v,width,color=color,label=label)
 ax.bar_label(bars,labels=[f'{a:.0f}' for a in v],padding=3,fontsize=8)
ax.set_xticks(x,['SVM','LSTM','LSTM +\nAttention','Joint\n(shared)','Joint\n(not shared)','PhoBERT','BamiBERT'],fontsize=9)
ax.set_ylim(0,94);ax.set_ylabel('Pair micro-F1 (%)');ax.set_yticks(np.arange(0,81,20))
ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.15),ncol=3,frameon=False,fontsize=9)
fig.tight_layout();fig.savefig(ROOT/'assets/complexity_groups.pdf',bbox_inches='tight');fig.savefig(ROOT/'assets/complexity_groups.png',dpi=220,bbox_inches='tight');plt.close(fig)
