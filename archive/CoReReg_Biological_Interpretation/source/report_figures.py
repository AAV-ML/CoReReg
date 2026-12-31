from pathlib import Path
import json,itertools
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
O=Path(__file__).resolve().parents[1];R=O/'results';F=O/'figures';TASKS='Production Production2 HepG2_bind HepG2_tr THLE_bind THLE_tr Liver'.split();AA='ACDEFGHIKLMNPQRSTVWY'
def read(n):return pd.read_csv(R/(n+'.csv'))
p=read('position_summary');p=p[p.model=='am_quadratic'];pair=read('pair_summary');pair=pair[pair.model=='am_quadratic'];res=read('single_residue_summary');grid=read('residue_pairs_all_5600');detail=read('checkpoint_and_intervention_105');alignment=read('attention_functional_alignment');alignment=alignment[alignment.model=='am_quadratic'];agr=read('grid_observational_agreement');sim=read('phenotype_profile_similarity');summary=json.loads((R/'summary.json').read_text())
(O/'protocol/figure_contract.md').write_text('''# Figure contract
Backend: Python/matplotlib, established project preference.
Claim: position sensitivity and centered residue-response profiles differ across phenotypes; attention and observational agreement are not universal biological validation.
Evidence: Bio1 position permutation / phenotype profiles; Bio2 all 21 functional interaction pairs; Bio3 all 140 residue-position responses per task; Bio4 all 400 combinations of each of 14 explicitly selected pairs; Bio5 actual attention and intervention diagnostics; no illustrative values.
Archetype: quantitative grids. All source CSVs retained. Main seeds42–46; SD describes training variability. No inferential significance stars.
Export: editable-text SVG, vector PDF, 600dpi PNG; white background, teal/orange and centered blue/red, masked low-support cells. Panel dimensions selected for legible labels. Attention axes are prompt-slot versus input position, never residue contacts.
''',encoding='utf8')
plt.rcParams.update({'font.family':'Arial','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False})
def save(fig,name):
 for ext in ['pdf','svg','png']:fig.savefig(F/f'{name}.{ext}',dpi=600,bbox_inches='tight',facecolor='white')
 fig.savefig(F/f'{name}_preview.png',dpi=135,bbox_inches='tight',facecolor='white');plt.close(fig)
def heat(ax,z,xlabels,ylabels,cmap='YlGnBu',vmin=None,vmax=None,annot=False):
 im=ax.imshow(z,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax);ax.set_xticks(range(len(xlabels)),xlabels);ax.set_yticks(range(len(ylabels)),ylabels);ax.tick_params(length=0)
 for side in ax.spines.values():side.set_visible(False)
 if annot:
  for i,j in itertools.product(range(len(ylabels)),range(len(xlabels))):
   if np.isfinite(z[i,j]):
    rgb=im.cmap(im.norm(z[i,j]))[:3];luma=np.dot(rgb,[.2126,.7152,.0722]);ax.text(j,i,f'{z[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if luma<.48 else '#1D3446')
 return im
fig,axes=plt.subplots(1,2,figsize=(10.2,3.6),gridspec_kw={'width_ratios':[1,.95]},layout='constrained');mat=p.pivot(index='task',columns='position',values='normalized_delta_MSE_mean').loc[TASKS].to_numpy();im=heat(axes[0],mat,list(range(1,8)),TASKS,annot=True);axes[0].set_title('a  Position importance',loc='left',weight='bold');axes[0].set_xlabel('Inserted-peptide position');fig.colorbar(im,ax=axes[0],shrink=.75,label='Permutation ΔMSE / training-label variance')
sm=sim.pivot(index='task_a',columns='task_b',values='residue_profile_spearman').loc[TASKS,TASKS].to_numpy();im=heat(axes[1],sm,TASKS,TASKS,'RdBu_r',-1,1,True);axes[1].tick_params(axis='x',labelrotation=65);axes[1].set_title('b  Residue-profile agreement',loc='left',weight='bold');fig.colorbar(im,ax=axes[1],shrink=.75,label='Spearman ρ');save(fig,'Bio1_positions_and_phenotypes')
fig,ax=plt.subplots(figsize=(7.1,5.8),layout='constrained');keys=list(itertools.combinations(range(1,8),2));pm=pair.pivot(index=['position_i','position_j'],columns='task',values='normalized_rms_mean').reindex(keys)[TASKS].to_numpy();im=heat(ax,pm,TASKS,[f'{i}–{j}'for i,j in keys],annot=True);ax.set_ylabel('Position pair');ax.tick_params(axis='x',labelrotation=35);ax.set_title('All 21 pairwise non-additivity scores',loc='left',weight='bold');fig.colorbar(im,ax=ax,label='RMS second-order difference / training-label SD',shrink=.75);save(fig,'Bio2_all_position_pairs')
fig,axes=plt.subplots(4,2,figsize=(10.3,9),layout='constrained');vmax=max(abs(res.normalized_effect_mean.min()),abs(res.normalized_effect_mean.max()));cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#D9D9D9')
for ax,t in zip(axes.flat,TASKS):
 d=res[res.task==t];m=d.pivot(index='position',columns='residue',values='normalized_effect_mean').reindex(columns=list(AA)).to_numpy();n=d.pivot(index='position',columns='residue',values='validation_n').reindex(columns=list(AA)).to_numpy();m[n<20]=np.nan;im=heat(ax,m,list(AA),list(range(1,8)),cm,-vmax,vmax);ax.set_title(t,loc='left',weight='bold');ax.set_ylabel('Position')
axes.flat[-1].axis('off');fig.colorbar(im,ax=list(axes.flat[:-1]),shrink=.5,label='Centered residue effect / training-label SD');save(fig,'Bio3_residue_profiles')
for task in TASKS:
 selected=grid[grid.task==task][['position_i','position_j']].drop_duplicates().to_numpy();fig,axes=plt.subplots(1,2,figsize=(9.4,4.4),layout='constrained');dd=grid[grid.task==task];limit=float(np.quantile(np.abs(dd.model_interaction_mean),.99))
 for ax,(i,j) in zip(axes,selected):
  d=dd[(dd.position_i==i)&(dd.position_j==j)];m=d.pivot(index='residue_i',columns='residue_j',values='model_interaction_mean').reindex(index=list(AA),columns=list(AA)).to_numpy();count=d.pivot(index='residue_i',columns='residue_j',values='validation_n').reindex(index=list(AA),columns=list(AA)).to_numpy();im=heat(ax,m,list(AA),list(AA),'RdBu_r',-limit,limit);ax.set_xlabel(f'Position {j}');ax.set_ylabel(f'Position {i}');ax.set_title(f'{task}: positions {i}–{j}',loc='left',weight='bold')
  for a,b in zip(*np.where(count<20)):ax.plot(b,a,'.',color='#343434',markersize=1.7)
 fig.colorbar(im,ax=axes,shrink=.8,extend='both',label='Centered model interaction (log2-label units)');fig.supxlabel('Dots: fewer than 20 observed validation sequences; color limits: 99th percentile',fontsize=7);save(fig,'Bio4_'+task+'_residue_pairs')
att=read('attention_all_heads');att=att[att.model=='am_quadratic'];fig,axes=plt.subplots(2,4,figsize=(10,5.1),layout='constrained');vmax=att.groupby(['task','query_slot','key_position']).attention.mean().max()
for ax,task in zip(axes.flat,TASKS):
 m=att[att.task==task].groupby(['query_slot','key_position']).attention.mean().unstack().to_numpy();im=heat(ax,m,list(range(1,8)),list(range(1,8)),'YlGnBu',0,vmax);ax.set_title(task,loc='left',weight='bold');ax.set_xlabel('Input position');ax.set_ylabel('Prompt slot')
axes.flat[-1].axis('off');fig.colorbar(im,ax=list(axes.flat[:-1]),shrink=.65,label='Mean attention weight');save(fig,'Bio5_prompt_attention')
fig,axes=plt.subplots(1,2,figsize=(9,3.3),layout='constrained');d=detail[detail.model=='am_quadratic'];means=d.groupby('task')[['baseline_validation_RMSE','amfusion_bypass_RMSE']].mean().loc[TASKS];x=np.arange(7)
for off,col,label,color in [(-.17,'baseline_validation_RMSE','Frozen model','#197E82'),(.17,'amfusion_bypass_RMSE','AMFusion bypass','#C07A3E')]:axes[0].bar(x+off,means[col],.32,label=label,color=color)
axes[0].set_xticks(x,TASKS,rotation=65);axes[0].set_ylabel('Validation RMSE');axes[0].legend(fontsize=7);axes[0].set_title('a  Inference-only intervention',loc='left',weight='bold')
al=alignment.groupby('task').key_attention_vs_position_importance_rho.agg(['mean','std']).loc[TASKS];axes[1].errorbar(x,al['mean'],yerr=al['std'],fmt='o',color='#197E82',capsize=3);axes[1].set_xticks(x,TASKS,rotation=65);axes[1].set_ylim(-.4,1.1);axes[1].axhline(0,color='gray',lw=.6);axes[1].set_ylabel('Spearman ρ (five-seed mean ± SD)');axes[1].set_title('b  Attention vs. position importance',loc='left',weight='bold');save(fig,'Bio6_attention_diagnostics')

def md_table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |'for row in rows)+'\n'
toppos=[];toppairs=[]
for task in TASKS:
 q=p[p.task==task].sort_values('normalized_delta_MSE_mean',ascending=False).head(3);pr=pair[pair.task==task].sort_values('normalized_rms_mean',ascending=False).head(3)
 toppos.append([task,'、'.join(str(x)for x in q.position),f'{q.iloc[0].normalized_delta_MSE_mean:.3f}',f'{int(q.iloc[0].top1)}/5'])
 toppairs.append([task,'、'.join(f'{int(r.position_i)}–{int(r.position_j)}'for r in pr.itertuples()),'、'.join(f'{int(r.top3)}/5'for r in pr.itertuples())])
examples=[]
for task,i,j,a,b in [('THLE_bind',5,7,'P','D'),('THLE_bind',5,7,'P','N'),('THLE_bind',5,7,'P','G'),('HepG2_bind',4,7,'D','R'),('HepG2_tr',2,3,'K','D'),('Liver',3,4,'E','W'),('Production',3,4,'D','I')]:
 r=grid[(grid.task==task)&(grid.position_i==i)&(grid.position_j==j)&(grid.residue_i==a)&(grid.residue_j==b)].iloc[0];examples.append([task,f'{a}{i}–{b}{j}',f'{r.model_interaction_mean:+.3f} ± {r.model_interaction_seed_sd:.3f}',int(r.validation_n),f'{r.observed_pair_excess:+.3f}',f'{int(r.positive_seeds)}/5'])
gates=d.groupby('task')[['gate_add','gate_multiply','baseline_validation_RMSE','amfusion_bypass_RMSE']].mean().loc[TASKS]
prod=res[res.task=='Production'].groupby('residue')[['centered_prediction_mean','observed_marginal_difference']].mean();corr=spearmanr(prod.centered_prediction_mean,prod.observed_marginal_difference).statistic
report='''# CoReReg 生物学解释与机制核查

## 核心结论

冻结模型显示稳定的表型特异性位置敏感度和非加性交互：生产、结合、转导及肝脏分布依赖的主要位置不同。Production的理化倾向与原论文报告的酸性残基富集、C/W减少相符。AMFusion确实参与模型预测，但其注意力不是残基接触图；现有结果不足以把特定双残基组合称为已实验验证的协同作用。

## 1. 分析范围与可复现性

使用七任务的开发验证集和42、43、44、45、46五个种子，读取TabM、AMFusion+TabM、最终CoReReg共105个冻结检查点。未训练、未调参、未改权重、未读取独立测试集。每次载入均验证检查点SHA256；原样预测复现的验证RMSE最大差异为1.11×10⁻⁸。注意力提取、输入扰动及临时绕过AMFusion均只用于事后解释，未修改正式模型文件。分析协议、抽样索引及所有正负结果完整保留。

位置编号1–7专指插入七肽内部的顺序，不是衣壳VP1的第1–7位。Fit4Function的七肽插入位点位于AAV9 VP1的588–589之间，位于可展示外源肽段的衣壳表面环区；本文没有结构坐标，因此不能把序列上的位置交互解释为已确定的空间接触。[Fit4Function原文](https://doi.org/10.1038/s41467-024-50555-y)

## 2. 哪些位置影响最大？

在每任务固定的2,048条验证序列上，每次只打乱一个位置，重复3次，所有种子和模型共用打乱顺序。重要性定义为ΔMSE=MSE(打乱后)−MSE(原输入)，除以训练标签方差作量纲标准化。它衡量对既定模型预测和误差的影响，不是方差解释比例，数值可超过1。

'''+md_table(['任务','前3位（按均值）','第一位标准化ΔMSE','第一位居首种子数'],toppos)+'''
Production主要依赖中段第3、4、5位；两种结合任务共同突出末端第7位；两种转导任务均以第2位为首，并强调2–4位区域；Liver以第3位为首。Production2的第7、3位接近，分别在3个和2个种子中居首，不宜把第7位写成稳定唯一决定位置。各位置的原始ΔMSE、预测变化RMS、逐种子值和重复置换值均已保存。

## 3. 哪些位置及残基组合呈非加性？

先在512个验证背景和两套随机供体上，对全部21个位点对计算二阶差分：

`δij = f(x) − f(x[i←di]) − f(x[j←dj]) + f(x[i←di,j←dj])`。

用其RMS除以训练标签标准差衡量交互强度。这个分数不是协同正负方向；供体改变会改变单条差分的参考。

'''+md_table(['任务','前3个位置对','各位置对进入前三的种子数'],toppairs)+'''
为解释具体残基，对每任务上述均值最强的两个位置对计算全部20×20组合，在另外128条验证背景上平均，并按验证集残基边际频率作加权双中心化：

`Iab = Fab − Σb pb Fab − Σa pa Fab + Σa,b pa pb Fab`。

这里Iab>0表示高于同一模型的边际加性预期，Iab<0表示低于该预期；正交互不代表该组合绝对表型高，也不代表适合构建新衣壳。位置对由同一批模型事后选取，后续组合分析为探索性描述。全部5,600条组合均保留，其中2,230条在原验证序列中有至少20条观测支持。展示例子包含支持及冲突证据：

'''+md_table(['任务','组合','模型I：均值±种子SD','真实组合数','观测边际超额','I>0种子数'],examples)+'''
“观测边际超额”定义为该组合的真实标签均值减去两处单残基条件均值，再加总体均值。它仅提供描述性对照，未控制其余五个位点、文库筛选及测量缺失。例如THLE结合P5–D7、P5–N7在模型与观测中均为正，P5–G7均为负，是值得讨论的背景依赖模式；但HepG2转导K2–D3及Production D3–I4出现模型与观测方向不一致，不能隐去或写成已验证协同。

进一步搜索“其余五个位点完全相同，两个变化位点构成完整2×2组合”的真实验证序列，七项任务全部为0组。因此当前数据不能直接提供严格匹配背景的实验双突变循环证据。模型交互、条件关联和实验上位性应分开表述。提供的五种子95%区间未作多重比较校正，不能用于筛选显著协同。

## 4. AMFusion是否捕获了具有生物学意义的交互？

需要分三层判断。

**模型使用证据：** 在不改变权重的推理阶段绕过AMFusion，七项验证任务的RMSE均升高。该分析表明已训练回归主干依赖增强表示，但不等同于重新训练的“无AMFusion消融”，不能据此估计模块独立收益。

'''+md_table(['任务','原模型验证RMSE','绕过AMFusion RMSE','加性门控g₀','乘性门控g₁'],[[task,*[f'{gates.loc[task,c]:.3f}'for c in ['baseline_validation_RMSE','amfusion_bypass_RMSE','gate_add','gate_multiply']]]for task in TASKS])+'''
**注意力对应证据：** 查询来自可学习提示，注意力矩阵的行是提示/输出槽位、列是输入位置，不是“残基i查询残基j”的物理接触概率。最终模型注意力归一熵约为0.936–0.988，整体较分散。按输入位置汇总的注意力与置换重要性的Spearman相关，在Production、Liver和THLE转导较高，但在HepG2结合和THLE结合约为0.029与0.057，不能把统一注意力热图当作跨表型可靠解释。[注意力解释方法学讨论](https://doi.org/10.18653/v1/N19-1357)

**生物学一致性证据：** Production在20种残基上对七位置平均后的模型响应，与验证标签的同口径边际差异总体一致。D/E为正，C/W为负，与Fit4Function原文对production-fit序列的描述一致。这是同源数据上的一致性，不是新的独立实验验证。模型输入没有理化属性表，所见电荷/残基类别趋势来自拟合后的序列响应。[原文Fig.2c及相关结果](https://pmc.ncbi.nlm.nih.gov/articles/PMC11297966/pdf/)

因此可以写“AMFusion参与形成与表型相关的上下文增强表示，整体模型复现部分已知序列偏好”，尚不能写“AMFusion已识别特定受体结合位点、结构接触或真实协同机制”。同样，TabM本身具有非线性交互；新增交互强度并不自动证明新增生物学机制。

## 5. 不同表型是否有不同序列决定因素？

有清楚的模型层面差异。将每个表型的140个位置×残基中心化响应组成特征谱，在两任务均有至少20条残基观测的坐标上比较：Production与Production2的Spearman相关为0.837；HepG2与THLE转导为0.819；THLE结合与Liver为0.861。Production与THLE结合为−0.886，与Liver为−0.809。这些是模型响应谱相关，不是同一组序列的实验表型相关，也不证明生产与递送之间存在因果权衡。

Production更偏好D/E以及部分小体积或极性残基，并抑制C/W；转导模型在多位置对K/R有较高响应。THLE结合第5位的P还强烈依赖第7位身份。可以据此讨论电荷、局部构象与上下文组合可能共同参与序列表型映射，但不能仅凭模型确认具体受体或转导步骤。原研究亦强调多种功能目标的关系可能并不一致。[Fit4Function讨论](https://www.nature.com/articles/s41467-024-50555-y)

Production2及功能任务所在文库已受到生产适应度筛选，且不同目标的有限标签覆盖范围不同；C在若干位置几乎没有观测，部分转导位置为0条。低于20条的残基位置在响应图中置灰，不作可靠偏好解读。生成的扰动可能离开该文库分布，因此正负模式均需要结合覆盖范围解释。

## 6. 推荐论文表述

在冻结模型的开发验证集上进行位置扰动和二阶预测差分分析发现，七项表型具有不同的序列敏感性。Production以插入片段中段第3位为主要敏感位置，细胞结合任务更突出第7位，而两种细胞转导任务均以第2位为首。Production的D/E正向响应及C/W负向响应与原始文库报道的残基分布特征一致。二阶分析揭示了位置及残基身份依赖的非加性响应，其中THLE结合第5位P与第7位D/N的组合呈正向模型交互，而与G的组合呈负向交互。注意力与扰动敏感性的一致程度随任务而变，且不存在可直接验证双突变效应的完整实验背景组合。因此这些结果支持模型学习到表型相关的上下文规律，但不足以确定残基相互作用的结构或生物学因果机制。

## 7. 文件说明

- `protocol/`：冻结分析口径、数据哈希、验证抽样索引、所选探索性位置对。
- `runs/`：105个检查点的复现、置换、二阶差分、注意力、单残基与双残基响应网格；不复制大型权重。
- `results/`：全部长表及均值、样本SD、未校正描述性区间、实验组合支持量、正负结果。
- `figures/`：Bio1位置与跨表型特征谱；Bio2全部位置交互；Bio3残基响应；Bio4各任务完整组合图；Bio5提示注意力；Bio6推理干预和注意力一致性。SVG/PDF为矢量，PNG为600dpi。
- `source/`：无训练分析与汇总绘图脚本，保留固定随机数及模型来源。

图注：Bio1a为五种子均值、各种子含三次位置置换；Bio1b为有足够观测支持的位置×残基谱相关。Bio2为两次供体扰动、512背景和五种子的平均RMS。Bio3在256背景上取平均，灰格为该残基位置验证观测<20。Bio4取128背景、五种子均值；黑点标记真实组合数<20，颜色范围为各任务绝对交互的99分位（超限饱和，原值全保留）。Bio5跨种子、分支、头和2,048序列平均，行不是物理残基节点。Bio6b误差线为五种子样本SD，非显著性区间。
'''
(O/'生物学解释分析报告.md').write_text(report,encoding='utf8')
(O/'论文补充段落.md').write_text(report.split('## 6. 推荐论文表述\n\n')[1].split('## 7.')[0],encoding='utf8')
print('Figures and report complete; Production marginal profile rho',corr)
