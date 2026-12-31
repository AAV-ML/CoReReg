"""Python-only figures from every prespecified result, without fitting models."""
import string
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from src.common import ROOT,SEEDS,TABM,TRADITIONAL,NEURAL,read,save,sha
F=ROOT/'figures';F.mkdir(exist_ok=True)
ORDER=TABM+NEURAL+TRADITIONAL
NAMES={'tabm':'TabM','residual':'Residual TabM','quadratic':'Quadratic TabM','am_tabm':'AM + TabM','am_residual':'AM + residual','am_quadratic':'AM + quadratic','ridge':'Ridge (deterministic)','random_forest':'Random forest','hist_gradient_boosting':'Histogram boosting','mlp':'MLP','cnn':'CNN','fit4function_lstm':'Fit4Function LSTM'}
COLORS=dict(zip(ORDER,['#78828A','#A78B63','#92709F','#527B9D','#438B86','#B65F46','#7389AB','#9F93A8','#7C9E91','#B7B7B7','#929292','#5E5E5E']))
STYLES=['-','--','-.',':',(0,(3,1,1,1,1,1))]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False,'axes.titlesize':8})
def export(fig,name,axes=None):
    for label,axis in zip(string.ascii_lowercase,fig.axes if axes is None else axes):axis.text(-.14,1.05,label,transform=axis.transAxes,fontweight='bold',fontsize=9,va='bottom')
    for ext in ['svg','pdf','png']:fig.savefig(F/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def points(ax,data,methods,metric):
    for j,m in enumerate(methods):
        vals=data[data.model==m].sort_values('seed')[metric].to_numpy();assert len(vals)==5
        ax.scatter(vals,j+np.linspace(-.13,.13,5),s=13,c=COLORS[m],zorder=3)
        ax.errorbar(vals.mean(),j,xerr=vals.std(ddof=1),fmt='|',color='black',capsize=2,lw=.8)
    ax.set_yticks(range(len(methods)),[NAMES[m] for m in methods]);ax.invert_yaxis();ax.set_xlabel(metric+' (lower is better)');ax.grid(axis='x',alpha=.15)

def main():
    assert read(ROOT/'analysis_complete.json')['status'].startswith('COMPLETE')
    d=pd.read_csv(ROOT/'test_per_seed.csv');summary=pd.read_csv(ROOT/'test_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.2,4.6),layout='constrained',sharey=True)
    for ax,metric in zip(axes,['RMSE','MAE']):points(ax,d[d.task=='production'],ORDER,metric)
    fig.suptitle('Production — historical test, five seeds',fontsize=10);export(fig,'production_performance')
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.3),layout='constrained')
    for i,task in enumerate(['huang_ly6a','huang_ly6c1']):
        for ax,metric in zip(axes[i],['RMSE','MAE']):points(ax,d[d.task==task],TABM,metric);ax.set_title(task.replace('huang_','Huang ').upper())
        axes[i,1].set_yticklabels([])
    fig.suptitle('External tasks — retrained models, historical tests (n=5)',fontsize=9);export(fig,'huang_performance')
    for task in ['production','huang_ly6a','huang_ly6c1']:
        arrays=[]
        for seed in SEEDS:
            with np.load(ROOT/f'evaluation/{task}/am_quadratic/s{seed}/predictions.npz') as z:arrays.append((seed,z['target'].copy(),z['prediction'].copy()))
        lo=min(float(min(y.min(),p.min())) for _,y,p in arrays);hi=max(float(max(y.max(),p.max())) for _,y,p in arrays);margin=(hi-lo)*.025;limits=[lo-margin,hi+margin]
        fig,axes=plt.subplots(2,3,figsize=(7.2,5.3),layout='constrained',sharex=True,sharey=True);meshes=[]
        for ax,(seed,y,p) in zip(axes.flat,arrays):
            meshes.append(ax.hexbin(y,p,gridsize=55,mincnt=1,cmap='Blues',extent=[*limits,*limits],linewidths=0))
            ax.plot(limits,limits,c='#555555',ls='--',lw=.6);ax.set(xlim=limits,ylim=limits,xlabel='Measured log2 phenotype',ylabel='Prediction',title=f'Seed {seed}');ax.set_aspect('equal',adjustable='box')
            r=d[(d.task==task)&(d.model=='am_quadratic')&(d.seed==seed)].iloc[0]
            ax.text(.04,.96,f'RMSE {r.RMSE:.4f}\nPearson {r.Pearson:.4f}',transform=ax.transAxes,va='top',fontsize=6,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        vmax=max(float(m.get_array().max()) for m in meshes)
        for m in meshes:m.set_norm(LogNorm(1,vmax))
        axes.flat[5].set_axis_off();r=summary[(summary.task==task)&(summary.model=='am_quadratic')].iloc[0]
        axes.flat[5].text(.03,.9,f'AMFusion + quadratic residual\n\nAll {len(arrays[0][1]):,} test samples\nFive separate checkpoints\nNo cross-seed ensemble\n\nRMSE {r.RMSE_mean:.4f} ± {r.RMSE_sd:.4f}\nMAE {r.MAE_mean:.4f} ± {r.MAE_sd:.4f}\n\nHistorical reused test',transform=axes.flat[5].transAxes,va='top',fontsize=7)
        fig.colorbar(meshes[0],ax=list(axes.flat[:5]),shrink=.6,label='Sequences per hexagon (log)');fig.suptitle(task.replace('_',' ')+' — final candidate',fontsize=10);export(fig,'scatter_'+task,list(axes.flat[:5]))
    ecdf=pd.read_csv(ROOT/'error_ecdf.csv');fig,axes=plt.subplots(1,3,figsize=(7.2,3.4),layout='constrained',sharey=True)
    handles=[];labels=[]
    for ax,task in zip(axes,['production','huang_ly6a','huang_ly6c1']):
        for j,m in enumerate(ORDER if task=='production' else TABM):
            part=ecdf[(ecdf.task==task)&(ecdf.model==m)];g=part.groupby('absolute_error').fraction.mean()
            line,=ax.plot(g.index,g.values,color=COLORS[m],ls=STYLES[j%5],lw=1.2 if m=='am_quadratic' else .8,label=NAMES[m])
            if task=='production':handles.append(line);labels.append(NAMES[m])
        ax.set(title=task.replace('huang_','').replace('production','Production'),xlabel='Absolute error',ylim=[0,1.01]);ax.grid(alpha=.12)
    axes[0].set_ylabel('Mean empirical CDF across five seeds');fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=6);export(fig,'error_distributions')
    # Actual coefficient/activation data were audited against all five local checkpoints.
    assert read(ROOT/'mechanism/reuse_audit.json')['status']=='PASS'
    co=pd.read_csv(ROOT/'mechanism/coefficients.csv');cu=pd.read_csv(ROOT/'mechanism/activation_curves.csv');ra=pd.read_csv(ROOT/'mechanism/amplitude_ratios.csv');iv=pd.read_csv(ROOT/'mechanism/zero_interventions.csv')
    fig,axes=plt.subplots(2,3,figsize=(7.2,5.5),layout='constrained')
    for col,layer in enumerate([2,3]):
        vals=co[co.layer==layer];bins=np.linspace(vals.coefficient.min(),vals.coefficient.max(),31)
        for j,(seed,g) in enumerate(vals.groupby('seed')):axes[0,col].hist(g.coefficient,bins=bins,histtype='step',ls=STYLES[j],label=str(seed),lw=.8)
        axes[0,col].axvline(0,c='grey',lw=.5);axes[0,col].set(title=f'Layer {layer}: coefficients',xlabel='Coefficient',ylabel='Channels')
        part=cu[cu.layer==layer]
        for j,(seed,g) in enumerate(part.groupby('seed')):
            axes[1,col].plot(g.x,g.curve_median,ls=STYLES[j],lw=.8,label=str(seed));axes[1,col].fill_between(g.x,g.curve_q10,g.curve_q90,alpha=.06)
        x=np.linspace(part.x.min(),part.x.max(),201);axes[1,col].plot(x,x.clip(0),c='black',ls='--',lw=.7,label='ReLU');axes[1,col].set(title=f'Layer {layer}: actual activation',xlabel='Training preactivation q01–q99',ylabel='Activation')
    axes[0,0].legend(fontsize=5,title='Seed');axes[1,0].legend(fontsize=5)
    for j,layer in enumerate([2,3]):
        v=ra[ra.layer==layer].L2_ratio;axes[0,2].scatter(j+np.linspace(-.12,.12,len(v)),v,s=15,color='#527B9D');axes[0,2].errorbar(j,v.mean(),yerr=v.std(ddof=1),fmt='_',c='black',capsize=2)
    axes[0,2].set(xticks=[0,1],xticklabels=['Layer 2','Layer 3'],ylabel='L2(quadratic) / L2(ReLU)',title='Fixed 1,024 training inputs')
    for j,kind in enumerate(['layer2','layer3','both']):
        v=iv[iv.zeroed==kind].RMSE_change_vs_original;axes[1,2].scatter(j+np.linspace(-.12,.12,len(v)),v,s=15,color='#B65F46')
    axes[1,2].axhline(0,c='grey',lw=.6);axes[1,2].set(xticks=[0,1,2],xticklabels=['Layer 2','Layer 3','Both'],ylabel='Development RMSE change',title='Inference-only zeroing\nNot a retrained ablation')
    fig.suptitle('Final candidate — five real checkpoints; no spectral encoder',fontsize=9);export(fig,'quadratic_mechanism')
    hh=pd.read_csv(ROOT/'all_training_histories.csv');fig,axes=plt.subplots(1,3,figsize=(7.2,2.8),layout='constrained',sharex=True)
    for ax,task in zip(axes,['production','huang_ly6a','huang_ly6c1']):
        for j,(seed,g) in enumerate(hh[(hh.task==task)&(hh.model=='am_quadratic')&(hh.epoch>=10)].groupby('seed')):ax.plot(g.epoch,g.RMSE,ls=STYLES[j],label=str(seed),lw=.8)
        ax.set(title=task.replace('huang_',''),xlabel='Epoch (shown from 10)',ylabel='Development RMSE')
    axes[0].legend(fontsize=5);export(fig,'training_stability')
    save(ROOT/'figures_complete.json',dict(status='GENERATED_PENDING_VISUAL_QA',primary_figures=8,outputs={p.name:sha(p) for p in F.iterdir() if p.suffix in ['.svg','.pdf','.png']}))
    print('EIGHT FIGURES EXPORTED',flush=True)
if __name__=='__main__':main()
