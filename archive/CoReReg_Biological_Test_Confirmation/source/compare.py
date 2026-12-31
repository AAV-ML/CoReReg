from pathlib import Path
import json,hashlib,zipfile,shutil
import numpy as np,pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parents[1];ROOT=O.parent;V=ROOT/'CoReReg_Biological_Interpretation';R=O/'results';F=O/'figures'
TASKS='Production Production2 HepG2_bind HepG2_tr THLE_bind THLE_tr Liver'.split();MODELS=['tabm','am_tabm','am_quadratic'];SEEDS=[42,43,44,45,46]
freeze=json.loads((O/'protocol/pre_test_freeze.json').read_text(encoding='utf8'))
def read(root,n):return pd.read_csv(root/'results'/f'{n}.csv')
def save(d,n):d.to_csv(R/f'{n}.csv',index=False,encoding='utf-8-sig');return d
def md(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n'
pv,pt=[read(p,'position_summary') for p in [V,O]];iv,it=[read(p,'pair_summary') for p in [V,O]]
pos=pv.merge(pt,on=['task','model','position'],suffixes=('_val','_test'));save(pos,'validation_test_positions')
pairs=iv.merge(it,on=['task','model','position_i','position_j'],suffixes=('_val','_test'));save(pairs,'validation_test_position_pairs')
rows=[]
for task in TASKS:
 for model in MODELS:
  p=pos[(pos.task==task)&(pos.model==model)];q=pairs[(pairs.task==task)&(pairs.model==model)]
  a=p.sort_values('normalized_delta_MSE_mean_val',ascending=False);b=p.sort_values('normalized_delta_MSE_mean_test',ascending=False)
  av=list(a.position);bt=list(b.position)
  rows.append(dict(task=task,model=model,validation_top1=av[0],test_top1=bt[0],validation_top3=','.join(map(str,av[:3])),test_top3=','.join(map(str,bt[:3])),top1_retained=av[0]==bt[0],top3_overlap=len(set(av[:3])&set(bt[:3])),position_rho=spearmanr(p.normalized_delta_MSE_mean_val,p.normalized_delta_MSE_mean_test).statistic,pair_rho=spearmanr(q.normalized_rms_mean_val,q.normalized_rms_mean_test).statistic,test_top1_seed_count=int(b.iloc[0].top1_test)))
rank=save(pd.DataFrame(rows),'ranking_consistency_21');core=rank[rank.model=='am_quadratic'].set_index('task').loc[TASKS]
perseed=[]
for kind,keys,value in [('position',['task','model','seed','position'],'normalized_delta_MSE'),('pair',['task','model','seed','position_i','position_j'],'normalized_rms')]:
 name='position_per_seed' if kind=='position' else 'pair_per_seed';z=read(V,name).merge(read(O,name),on=keys,suffixes=('_val','_test'))
 for (task,model,seed),d in z.groupby(['task','model','seed']):perseed.append(dict(task=task,model=model,seed=seed,analysis=kind,spearman=spearmanr(d[value+'_val'],d[value+'_test']).statistic))
save(pd.DataFrame(perseed),'ranking_per_seed_210')
sv,st=[read(p,'single_residue_summary') for p in [V,O]];ss=sv.merge(st,on=['task','position','residue'],suffixes=('_val','_test'));save(ss,'validation_test_single_residues')
profile=[]
for task,d in ss.groupby('task'):
 mask=(d.validation_n>=20)&(d.test_n>=20);x=d[mask]
 profile.append(dict(task=task,n_supported=len(x),rho=spearmanr(x.normalized_effect_mean_val,x.normalized_effect_mean_test).statistic,sign_agreement=float((np.sign(x.normalized_effect_mean_val)==np.sign(x.normalized_effect_mean_test)).mean())))
profile=save(pd.DataFrame(profile),'residue_profile_consistency')
gv,gt=[read(p,'residue_pairs_all_5600') for p in [V,O]];g=gv.merge(gt,on=['task','position_i','position_j','residue_i','residue_j'],suffixes=('_val','_test'));assert len(g)==5600
g['same_model_sign']=np.sign(g.model_interaction_mean_val)==np.sign(g.model_interaction_mean_test);g['supported_both']=(g.validation_n>=20)&(g.test_n>=20);save(g,'validation_test_residue_pairs_5600')
gs=[]
for (task,i,j),d in g.groupby(['task','position_i','position_j']):
 for scope,x in [('all',d),('support20_both',d[d.supported_both])]:
  gs.append(dict(task=task,position_i=i,position_j=j,scope=scope,n=len(x),rho=spearmanr(x.model_interaction_mean_val,x.model_interaction_mean_test).statistic if len(x)>2 else np.nan,sign_agreement=x.same_model_sign.mean(),mean_abs_change=np.abs(x.model_interaction_mean_test-x.model_interaction_mean_val).mean()))
gs=save(pd.DataFrame(gs),'fixed_grid_consistency_28')
named=[]
for task,i,j,a,b in freeze['named_examples']:
 z=g[(g.task==task)&(g.position_i==i)&(g.position_j==j)&(g.residue_i==a)&(g.residue_j==b)];assert len(z)==1;named.append(z)
named=save(pd.concat(named),'fixed_named_examples_7')
aa=read(V,'attention_functional_alignment').merge(read(O,'attention_functional_alignment'),on=['task','model','seed'],suffixes=('_val','_test'));save(aa,'attention_alignment_comparison')
dd=read(O,'checkpoint_and_intervention_105');assert len(dd)==105 and dd.prediction_replay_max_difference.max()<1e-4
for task in TASKS:
 assert json.loads((O/'protocol'/f'{task}_selected_pairs.json').read_text())['pairs']==freeze['candidates'][task+'_selected_pairs']['pairs']
cp=read(V,'checkpoint_and_intervention_105').merge(dd,on=['task','model','seed']);assert (cp.checkpoint_sha256_x==cp.checkpoint_sha256_y).all()
summary={'checkpoints':105,'test_examples':{task:json.loads((O/'protocol'/f'{task}_data.json').read_text())['test_n'] for task in TASKS},'checkpoint_hashes_match_validation':True,'max_prediction_replay_difference':float(dd.prediction_replay_max_difference.max()),'max_RMSE_replay_difference':float(dd.rmse_replay_difference.max()),'top1_retained':int(core.top1_retained.sum()),'all_fixed_grid_sign_agreement':float(g.same_model_sign.mean()),'supported_both_sign_agreement':float(g[g.supported_both].same_model_sign.mean()),'n_supported_both':int(g.supported_both.sum()),'named_examples_same_sign':int(named.same_model_sign.sum()),'test_experimental_quartets':int(read(O,'experimental_quartet_support').n_experimental_rectangles.sum()),'no_retraining':True,'no_candidate_reselection':True}
(R/'confirmation_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
(O/'protocol/figure_contract.md').write_text('Python/matplotlib quantitative comparison grids. Claim: determine which frozen validation conclusions persist on held-out sequences. Figures map seven-position rankings, 21-pair rankings, 140 residue profiles and exactly seven preselected examples to validation/test agreement. Five training seeds, descriptive means and sample SD, no significance stars; full source CSVs. SVG editable text/PDF vector/600dpi PNG. No candidate reselection.',encoding='utf8')
plt.rcParams.update({'font.family':'Arial','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def figsave(fig,n):
 for ext in ['svg','pdf','png']:fig.savefig(F/f'{n}.{ext}',dpi=600,bbox_inches='tight',facecolor='white')
 fig.savefig(F/f'{n}_preview.png',dpi=135,bbox_inches='tight',facecolor='white');plt.close(fig)
fig,axs=plt.subplots(2,4,figsize=(10.8,5.5),layout='constrained')
for ax,task in zip(axs.flat,TASKS):
 z=pos[(pos.task==task)&(pos.model=='am_quadratic')].sort_values('position')
 for suffix,color,label in [('val','#237F82','Validation'),('test','#C57A3D','Test')]:ax.errorbar(z.position,z['normalized_delta_MSE_mean_'+suffix],yerr=z['normalized_delta_MSE_std_'+suffix],marker='o',ms=3,color=color,label=label,capsize=2)
 ax.set_title(task,loc='left',weight='bold');ax.set_xticks(range(1,8));ax.set_xlabel('Peptide position');ax.set_ylabel('Normalized permutation ΔMSE')
axs.flat[-1].axis('off');h,l=axs.flat[0].get_legend_handles_labels();axs.flat[-1].legend(h,l,loc='center');figsave(fig,'Test1_position_confirmation')
fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained');labels=[]
for k,r in enumerate(named.itertuples()):
 labels.append(f'{r.task}: {r.residue_i}{r.position_i}-{r.residue_j}{r.position_j}')
 axs[0].errorbar(k-.12,r.model_interaction_mean_val,yerr=r.model_interaction_seed_sd_val,fmt='o',ms=4,color='#237F82',capsize=2,label='Validation' if k==0 else None)
 axs[0].errorbar(k+.12,r.model_interaction_mean_test,yerr=r.model_interaction_seed_sd_test,fmt='o',ms=4,color='#C57A3D',capsize=2,label='Test' if k==0 else None)
axs[0].axhline(0,color='gray',lw=.7);axs[0].set_xticks(range(7),labels,rotation=65,ha='right');axs[0].set_ylabel('Centered model interaction (log2-label units)');axs[0].legend();axs[0].set_title('a  Seven fixed candidates (mean ± seed SD)',loc='left',weight='bold')
for task in TASKS:
 z=g[(g.task==task)&g.supported_both];axs[1].scatter(z.model_interaction_mean_val,z.model_interaction_mean_test,s=9,alpha=.5,label=task)
lim=max(np.abs(g[g.supported_both].model_interaction_mean_val).max(),np.abs(g[g.supported_both].model_interaction_mean_test).max())*1.05;axs[1].plot([-lim,lim],[-lim,lim],ls='--',color='gray',lw=.7);axs[1].set_xlabel('Validation interaction');axs[1].set_ylabel('Test interaction');axs[1].legend(fontsize=6);axs[1].set_title('b  All pairs supported in both splits',loc='left',weight='bold');figsave(fig,'Test2_fixed_residue_combinations')
fig,ax=plt.subplots(figsize=(7.2,3.6),layout='constrained');z=core[['position_rho','pair_rho']].join(profile.set_index('task')[['rho']]);mat=z.to_numpy();im=ax.imshow(mat,cmap='YlGnBu',vmin=-1,vmax=1,aspect='auto');ax.set_xticks(range(3),['Position importance (7)','Pair interaction (21)','Residue profile (supported)']);ax.set_yticks(range(7),TASKS)
for i in range(7):
 for j in range(3):ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='white' if mat[i,j]>.4 else 'black')
fig.colorbar(im,ax=ax,label='Validation-test Spearman correlation');figsave(fig,'Test3_profile_consistency')
posrows=[[task,r.validation_top3,r.test_top3,f'{r.position_rho:.3f}',f'{r.pair_rho:.3f}',f'{int(r.test_top1_seed_count)}/5'] for task,r in core.iterrows()]
examrows=[[r.task,f'{r.residue_i}{r.position_i}–{r.residue_j}{r.position_j}',f'{r.model_interaction_mean_val:+.3f} ± {r.model_interaction_seed_sd_val:.3f}',f'{r.model_interaction_mean_test:+.3f} ± {r.model_interaction_seed_sd_test:.3f}',int(r.test_n),f'{r.observed_pair_excess_test:+.3f}','一致' if r.same_model_sign else '不一致'] for r in named.itertuples()]
attention=aa[aa.model=='am_quadratic'].groupby('task')[['key_attention_vs_position_importance_rho_val','key_attention_vs_position_importance_rho_test']].mean().loc[TASKS]
bypass=dd[dd.model=='am_quadratic'].groupby('task')[['baseline_test_RMSE','amfusion_bypass_RMSE']].mean().loc[TASKS]
report='''# CoReReg 测试集生物学解释复核报告

## 1. 固定方案与完整性

本次按用户要求，在七项任务既有测试集上复核验证集解释结论。模型、检查点、随机种子42–46、数据划分、训练标签尺度、候选位置对及7个既有例子固定，无训练或调参。TabM、AMFusion+TabM、CoReReg共105个检查点，SHA256全部与上一轮一致。候选为验证集选定的14个位置对，共5600种残基组合；没有根据测试结果更换候选。

原方法保持：2048个测试背景×3次位置置换；512个背景×2套供体用于全部21位置对；256个背景用于全部7×20残基替换；另外128个背景用于已选位置对的400组合。每任务固定随机数20261215+任务序号，模型/种子共享抽样和扰动。两个供体的RMS分别计算再平均。单残基与双残基中心化沿用原验证集频率，以保持比较参照不变；测试观测支持量和观测边际超额由测试序列计算。

以下为五种子均值；±为样本SD(ddof=1)，只描述训练随机性，不是生物学重复。相关、符号一致率和排名重合均为描述性复核，未开展候选显著性筛选。未重新计算模型选点。

'''+md(['任务','测试样本数'],[[t,summary['test_examples'][t]] for t in TASKS])+f'\n原始测试预测复现最大绝对差为{summary["max_prediction_replay_difference"]:.3g}，RMSE最大差为{summary["max_RMSE_replay_difference"]:.3g}。测试序列在各自任务内唯一，与各自开发集无交集。\n\n'
report+='''## 2. 位置与位置对是否一致

'''+md(['任务','验证前3位','测试前3位','位置排名ρ','21位置对ρ','测试首位居首种子'],posrows)+f'\n七任务中，五种子平均排名第一的位置有{summary["top1_retained"]}/7与验证集相同。具体次序变化全部列出，不能将相近位置的名次变化解释为明确生物学差异。\n\n'
report+='''## 3. 固定残基组合是否复现

正值表示高于同一模型在固定验证频率下的加性参照，负值表示低于参照；不是绝对高/低表型，也不是已实验确认的协同。以下严格保留此前7个例子，包括此前与观测冲突的例子。

'''+md(['任务','固定组合','验证模型I','测试模型I','测试组合数','测试观测超额','模型方向'],examrows)
report+=f'\n7个既有例子中{summary["named_examples_same_sign"]}个模型方向一致。全部5600组合符号一致率{summary["all_fixed_grid_sign_agreement"]:.1%}；两划分均至少20条观测的{summary["n_supported_both"]}组合中为{summary["supported_both_sign_agreement"]:.1%}。弱效应接近零时容易变号，不能把符号一致率解释为机制准确率。逐位置对的相关、绝对变化和支持量见fixed_grid_consistency_28.csv。\n\n'
report+=f'真实测试集中匹配其余五位的完整2×2实验矩形共{summary["test_experimental_quartets"]}组；逐任务和位置对统计见experimental_quartet_support.csv。模型交互与未经背景匹配的观测超额有混杂，不直接构成生物学因果证据。\n\n'
report+='## 4. AMFusion与表型特异性\n\n'+md(['任务','验证注意力–重要性ρ','测试注意力–重要性ρ','测试RMSE','推理绕过RMSE'],[[t,f'{attention.loc[t].iloc[0]:.3f}',f'{attention.loc[t].iloc[1]:.3f}',f'{bypass.loc[t].iloc[0]:.3f}',f'{bypass.loc[t].iloc[1]:.3f}'] for t in TASKS])
report+='\n注意力行仍是学习提示槽位，不能作为残基接触概率。绕过AMFusion是推理干预，说明既有主干对表示的依赖，不能替代重训消融或归因全部交互。\n\n'+md(['任务','两集均充分支持的残基坐标','残基谱ρ','残基响应方向一致率'],[[r.task,r.n_supported,f'{r.rho:.3f}',f'{r.sign_agreement:.1%}'] for r in profile.itertuples()])
report+='\n表型之间的模型响应谱相关另见phenotype_profile_similarity.csv，仅反映不同数据背景下的模型规律，不是同一序列的真实表型相关。\n\n## 5. 解释边界与复现\n\nProduction测试集曾用于历史模型探索，本轮是冻结模型的测试集解释复核，不能称从未接触的独立确认。其他任务历史使用见既有数据核查；本轮未根据任何测试结果选模型、调整阈值或残基组合。验证集也是既有模型开发使用的数据，跨划分一致性不能消除同文库偏差、缺失标签筛选和扰动离开原始分布的风险。模型种子SD和t区间不包含实验噪声、数据抽样或探索性选择不确定性。\n\n每项原始结果、正负方向、注意力及预测均保存在runs/，汇总及对照为results/CSV；protocol/保存事前冻结文件、抽样索引及数据哈希。source/保留分析、汇总和本报告生成脚本。没有覆盖旧验证结果、原论文或正式权重。\n'
agreement=read(O,'grid_observational_agreement')
report+='\n## 6. 完整观测关联与结论\n\n'+md(['任务','固定位置对','测试支持>=20组合数','模型I与观测超额ρ','方向一致率'],[[r.task,f'{r.position_i}–{r.position_j}',r.n_pairs_support20,f'{r.model_vs_observational_excess_rho:.3f}',f'{r.sign_agreement_fraction:.1%}'] for r in agreement.itertuples()])
report+='\n虽然7个固定例子在测试集中的观测超额方向均与模型一致，但全部候选的模型—观测一致性明显较弱，不能外推为所有交互均已验证。此前验证集上K2–D3和D3–I4的观测方向冲突仍保留；此次同向不消除其他背景混杂。\n\n'
simv=read(V,'phenotype_profile_similarity');simt=read(O,'phenotype_profile_similarity');sim=simv.merge(simt,on=['task_a','task_b'],suffixes=('_val','_test'));save(sim,'cross_phenotype_comparison')
chosen=[('Production','Production2'),('HepG2_tr','THLE_tr'),('THLE_bind','Liver'),('Production','THLE_bind'),('Production','Liver')]
cr=[]
for a,b in chosen:
 r=sim[(sim.task_a==a)&(sim.task_b==b)].iloc[0];cr.append([a+' / '+b,f'{r.residue_profile_spearman_val:.3f}',f'{r.residue_profile_spearman_test:.3f}'])
report+=md(['表型对','验证残基谱ρ','测试残基谱ρ'],cr)
report+='\n此表每批数据均使用两任务各自支持>=20的残基坐标，因覆盖不同，坐标集合可略有差异；用于复核总体方向，不对两次相关差异作显著性解释。\n\n综合结论：位置偏好及单残基响应基本保持；Production2第7位不是跨划分稳定唯一首位，THLE结合第7与第5位接近。固定组合的模型非加性方向较稳定，但21位置对的强度排名一致性因任务而异，尤其HepG2结合较弱。两个结合任务的注意力与功能重要性仍缺少一致性。当前证据支持冻结模型的上下文响应在不同同源序列背景中具有一定稳定性，不能确认为结构接触、真实实验上位性或独立文库泛化。\n'
report=report.replace('## 1. 固定方案与完整性',f'主要结果：6/7任务首位位置保持；7/7既有例子模型方向保持；全部固定组合方向一致率{summary["all_fixed_grid_sign_agreement"]:.1%}；单残基谱一致性高，但位置对强度排序及模型与观测关联只部分一致。\n\n## 1. 固定方案与完整性',1)
(O/'测试集解释复核报告.md').write_text(report,encoding='utf8')
print(json.dumps(summary,ensure_ascii=False,indent=2));print(core.to_string());print(named[['task','residue_i','residue_j','model_interaction_mean_test','observed_pair_excess_test']].to_string(index=False))
