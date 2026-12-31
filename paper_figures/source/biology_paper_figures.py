from pathlib import Path
import itertools
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
O=Path(__file__).resolve().parent.parent;F=O/'figures'
F.mkdir(exist_ok=True)
(O/'qa').mkdir(exist_ok=True)
def read(n,split='test'):return pd.read_csv(O/'source_data'/split/(n+'.csv'))
T='Production Production2 HepG2_bind HepG2_tr THLE_bind THLE_tr Liver'.split();AA='ACDEFGHIKLMNPQRSTVWY';TEAL='#237D83';ORANGE='#C27C42';NAVY='#173C50'
seq=LinearSegmentedColormap.from_list('seq',['#F2F7F7','#A2CDCE',TEAL,NAVY]);div=LinearSegmentedColormap.from_list('div',[NAVY,'#79B7C2','#FAFAF7','#DEB591','#A45A2B'])
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelcolor':NAVY,'text.color':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,'axes.edgecolor':'#59717D','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False,'savefig.facecolor':'white'})
def save(fig,n):
 for ext in ['pdf','svg','png']:fig.savefig(F/(n+'.'+ext),dpi=600,bbox_inches='tight')
 fig.savefig(O/'qa'/(n+'_preview.png'),dpi=150,bbox_inches='tight');plt.close(fig)
def heat(ax,z,x,y,cmap,vmin,vmax,annot=False):
 im=ax.imshow(z,cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto');ax.set_xticks(range(len(x)),x);ax.set_yticks(range(len(y)),y);ax.tick_params(length=0)
 for sp in ax.spines.values():sp.set_visible(False)
 if annot:
  for i,j in itertools.product(range(len(y)),range(len(x))):
   if np.isfinite(z[i,j]):
    lum=np.dot(im.cmap(im.norm(z[i,j]))[:3],[.2126,.7152,.0722]);ax.text(j,i,f'{z[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if lum<.5 else NAVY)
 return im
p=read('position_summary');p=p[p.model=='am_quadratic'];sim=read('phenotype_profile_similarity')
fig,axs=plt.subplots(2,1,figsize=(7.15,6.1),layout='constrained',gridspec_kw={'height_ratios':[.82,1]})
z=p.pivot(index='task',columns='position',values='normalized_delta_MSE_mean').loc[T].to_numpy();im=heat(axs[0],z,range(1,8),T,seq,0,1.35,True);axs[0].set_xlabel('Inserted-peptide position');axs[0].set_title('a  Position importance on test backgrounds',loc='left',weight='bold');fig.colorbar(im,ax=axs[0],label='ΔMSE / training-label variance',shrink=.8)
z=sim.pivot(index='task_a',columns='task_b',values='residue_profile_spearman').loc[T,T].to_numpy();im=heat(axs[1],z,T,T,div,-1,1,True);axs[1].tick_params(axis='x',labelrotation=35);axs[1].set_title('b  Cross-phenotype residue-response profiles',loc='left',weight='bold');fig.colorbar(im,ax=axs[1],label='Spearman correlation',shrink=.8);save(fig,'figure4_biology')
named=read('fixed_named_examples_7');grid=read('validation_test_residue_pairs_5600');fig,axs=plt.subplots(1,2,figsize=(7.15,4.0),layout='constrained',gridspec_kw={'width_ratios':[1.12,1]})
yy=np.arange(7)
for off,suf,c,l,mark in [(-.12,'val',TEAL,'Validation','o'),(.12,'test',ORANGE,'Test','s')]:axs[0].errorbar(named['model_interaction_mean_'+suf],yy+off,xerr=named['model_interaction_seed_sd_'+suf],fmt=mark,ms=3.4,color=c,capsize=2,label=l)
labs=[f'{r.task}\n{r.residue_i}{r.position_i}–{r.residue_j}{r.position_j}'for r in named.itertuples()];axs[0].set_yticks(yy,labs,fontsize=7);axs[0].invert_yaxis();axs[0].axvline(0,color='#AAA',lw=.7);axs[0].set_xlabel('Model interaction (log2-label units)');axs[0].legend(fontsize=7,loc='lower right');axs[0].set_title('a  Fixed residue combinations',loc='left',weight='bold')
palette=['#173C50','#358B95','#70AEB3','#A3B6BA','#C27C42','#D4A477','#8A6586']
for t,c in zip(T,palette):
 d=grid[(grid.task==t)&grid.supported_both];axs[1].scatter(d.model_interaction_mean_val,d.model_interaction_mean_test,s=6,alpha=.55,label=t,color=c,edgecolors='none')
axs[1].plot([-3,3],[-3,3],ls='--',color='#999',lw=.7);axs[1].set_xlabel('Validation interaction');axs[1].set_ylabel('Test interaction');axs[1].set_title('b  Shared-support combinations',loc='left',weight='bold');axs[1].legend(fontsize=6,loc='upper left');save(fig,'figure5_interactions')
d=read('checkpoint_and_intervention_105');d=d[d.model=='am_quadratic'];b=d.groupby('task')[['baseline_test_RMSE','amfusion_bypass_RMSE']].mean().loc[T];al=read('attention_alignment_comparison');al=al[al.model=='am_quadratic'];fig,axs=plt.subplots(1,2,figsize=(7.15,3.2),layout='constrained');y=np.arange(7)
for off,col,c,l in [(-.17,'baseline_test_RMSE',TEAL,'Frozen model'),(.17,'amfusion_bypass_RMSE',ORANGE,'AMFusion bypass')]:axs[0].barh(y+off,b[col],.3,color=c,label=l)
axs[0].set_yticks(y,T);axs[0].invert_yaxis();axs[0].set_xlabel('Test RMSE');axs[0].legend(fontsize=7,loc='lower right');axs[0].set_title('a  Inference intervention',loc='left',weight='bold')
for off,suf,c,l,mark in [(-.12,'val',TEAL,'Validation','o'),(.12,'test',ORANGE,'Test','s')]:
 a=al.groupby('task')['key_attention_vs_position_importance_rho_'+suf].agg(['mean','std']).loc[T];axs[1].errorbar(a['mean'],y+off,xerr=a['std'],fmt=mark,ms=3,color=c,capsize=2,label=l)
axs[1].set_yticks(y,T);axs[1].invert_yaxis();axs[1].axvline(0,color='#AAA',lw=.7);axs[1].set_xlabel('Attention–importance Spearman ρ');axs[1].set_title('b  Attention alignment',loc='left',weight='bold');axs[1].legend(fontsize=7,loc='lower left');save(fig,'figure6_diagnostics')
# Supplementary accuracy figures: retain original rounding protocol.
m=pd.read_csv(O/'source_data/task_summary_35.csv').pivot(index='task',columns='model',values='RMSE_mean').loc[T].round(4);c=m.am_quadratic
mods=['fit4function_lstm','tabm','am_tabm','am_residual'];names=['LSTM','TabM','A+T','A+R'];red=100*m[mods].sub(c,axis=0).div(m[mods]);red.to_csv(O/'source_data/supplementary_reduction_rounded4.csv')
fig,ax=plt.subplots(figsize=(6.5,2.5),layout='constrained');med=red.median().to_numpy();ax.barh(range(4),med,color=TEAL,height=.5);ax.set_yticks(range(4),names);ax.invert_yaxis();ax.set_xlim(0,4.5);ax.set_xlabel('Median RMSE reduction (%)')
for i,v in enumerate(med):ax.text(v+.06,i,f'{v:.2f}%',va='center')
save(fig,'supp1_performance')
fig,axs=plt.subplots(1,2,figsize=(7.15,3.25),layout='constrained',sharey=True)
for ax,mod,col,title in zip(axs,['tabm','am_residual'],[TEAL,ORANGE],['a  vs TabM','b  vs A+R']):
 ax.scatter(red[mod],range(7),color=col,s=27);ax.axvline(0,color='#999',lw=.7,ls='--');ax.set_yticks(range(7),T);ax.set_xlabel('RMSE reduction (%)');ax.set_title(title,loc='left',weight='bold')
axs[0].invert_yaxis();save(fig,'supp2_performance')
fig,ax=plt.subplots(figsize=(6.5,3.3),layout='constrained');ds=m.am_residual-c;ax.barh(range(7),ds,color=[TEAL if x>=0 else ORANGE for x in ds],height=.48);ax.set_yticks(range(7),T);ax.invert_yaxis();ax.axvline(0,color='#999',lw=.7);ax.set_xlim(-.002,.010);ax.set_xlabel('Mean RMSE difference (A+R − CoReReg)')
for i,v in enumerate(ds):ax.text(v+(.00012 if v>=0 else -.00012),i,f'{v:.4f}',va='center',ha='left' if v>=0 else 'right')
save(fig,'supp3_performance')
res=read('single_residue_summary');fig,axs=plt.subplots(4,2,figsize=(7.15,7.1),layout='constrained');cm=div.copy();cm.set_bad('#D1D5D7');lim=max(abs(res.normalized_effect_mean.min()),abs(res.normalized_effect_mean.max()))
for ax,t in zip(axs.flat,T):
 d=res[res.task==t];z=d.pivot(index='position',columns='residue',values='normalized_effect_mean').reindex(columns=list(AA)).to_numpy();n=d.pivot(index='position',columns='residue',values='test_n').reindex(columns=list(AA)).to_numpy();z[n<20]=np.nan;im=heat(ax,z,list(AA),range(1,8),cm,-lim,lim);ax.tick_params(labelsize=6);ax.set_title(t,loc='left',weight='bold',fontsize=8);ax.set_ylabel('Position',fontsize=7)
axs.flat[-1].axis('off');fig.colorbar(im,ax=list(axs.flat[:-1]),shrink=.6,label='Centered response / training-label SD');save(fig,'supp4_residue_profiles')
pi=read('validation_test_position_pairs');pi=pi[pi.model=='am_quadratic'];keys=list(itertools.combinations(range(1,8),2));fig,axs=plt.subplots(1,2,figsize=(7.15,5.5),layout='constrained',sharey=True);limit=max(pi.normalized_rms_mean_val.max(),pi.normalized_rms_mean_test.max())
for ax,suf,title in zip(axs,['val','test'],['a  Validation backgrounds','b  Test backgrounds']):
 z=pi.pivot(index=['position_i','position_j'],columns='task',values='normalized_rms_mean_'+suf).reindex(keys)[T].to_numpy();im=heat(ax,z,T,[f'{i}–{j}' for i,j in keys],seq,0,limit);ax.tick_params(axis='x',labelrotation=65,labelsize=6.5);ax.set_title(title,loc='left',weight='bold');ax.set_ylabel('Position pair')
fig.colorbar(im,ax=axs,shrink=.75,label='RMS second-order difference / training-label SD');save(fig,'supp5_position_pairs')
print('Eight figures complete')
