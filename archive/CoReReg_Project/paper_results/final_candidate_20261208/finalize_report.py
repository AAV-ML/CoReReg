from pathlib import Path
import json
import pandas as pd
from src.common import ROOT,read,save,sha,METRICS
from analyze_results import LABELS,fmt
W=ROOT
assert read(W/'analysis_audit.json')['status']=='PASS'
d=pd.read_csv(W/'test_summary.csv');p=pd.read_csv(W/'paired_summary.csv');cost=pd.read_csv(W/'complexity_summary.csv')
lines=['# 冻结最终候选：正式论文实验结论（2026-12-09）','','最终候选固定为One-hot → AMFusion → 通道自适应二次残差TabM。120个结果单元全部保留；31个历史检查点复用、85次新拟合、4行确定性Ridge引用。五种子为17、43、44、45、46，未跨种子集成。','',
'## 测试证据的性质','','Production的30549条测试ID与历史v22完全一致；Huang测试也曾被旧模型使用。保存的选点代码以开发验证指标选择检查点，当前候选由用户在本次测试前指定；但不能排除历史测试结果对长期研发的间接影响。因此下面是历史复用划分上的固定模型评价，不是全新盲测。数据划分、标签处理、架构和超参数在本轮测试后均未改变。','',
'## 固定候选在三个任务上的结果','','|任务|RMSE|MAE|R²|Pearson|Spearman|','|---|---:|---:|---:|---:|---:|']
for r in d[d.model=='am_quadratic'].to_dict('records'):lines.append('|'+ '|'.join([r['task']]+[fmt(r[m+'_mean'],r[m+'_sd']) for m in METRICS])+'|')
lines+=['','## 配对证据','','下表为固定候选相对每个对照的全部比较。正值表示误差降低；改善种子数不等于统计显著性。','', '|任务|对照|平均RMSE改善±样本SD|RMSE改善种子数|平均MAE改善|MAE改善种子数|','|---|---|---:|---:|---:|---:|']
for r in p[p.scope=='primary_candidate'].itertuples():lines.append(f'|{r.task}|{LABELS[r.comparator]}|{fmt(r.RMSE_gain_mean,r.RMSE_gain_sd)}|{int(r.RMSE_wins)}/5|{r.MAE_gain_mean:+.6f}|{int(r.MAE_wins)}/5|')
lines+=['','## 逐任务判断','']
for task,g in d.groupby('task',sort=False):
    rank=g.sort_values('RMSE_mean');candidate=g[g.model=='am_quadratic'].iloc[0];best=rank.iloc[0]
    lines.append(f'- {task}：固定候选平均RMSE {candidate.RMSE_mean:.6f}，本组预设对照中平均RMSE最低的是{LABELS[best.model]}（{best.RMSE_mean:.6f}）。这只是在该任务、该固定配置和划分内的排序，不改变预先指定候选。')
    for comparator in ['tabm','am_residual']:
        r=p[(p.task==task)&(p.scope=='primary_candidate')&(p.comparator==comparator)].iloc[0]
        lines.append(f'  相对{LABELS[comparator]}：平均RMSE变化按改善方向计为{r.RMSE_gain_mean:+.6f}，{int(r.RMSE_wins)}/5种子改善；MAE改善{r.MAE_gain_mean:+.6f}。'+('五次方向一致，仍不等于显著或普适优势。' if r.RMSE_wins==5 else '未在所有预设种子上改善，不能称为稳定全面胜出。'))
lines+=['','## 跨任务综合判断','',
'AMFusion在三个任务、三种主干背景下均降低平均RMSE，所有对应的五种子方向一致。但这些配对来自三个共享划分的任务，不能把45个方向当作45个独立数据集。当前跨任务证据对AMFusion的支持更一致。',
'二次项的增益具有任务依赖性：固定AMFusion后，相对普通残差，在Production和Ly6a上均为5/5种子RMSE改善；Ly6c1仅2/5改善且平均RMSE略差。Ly6c1上的AMFusion＋原始TabM平均RMSE最低，最终候选相对它为0/5改善、RMSE平均增加0.003131。Ly6a上最终候选RMSE略低于AMFusion＋原始TabM，但MAE略高。不能把最终候选称为所有任务、所有指标均最优。',
'不使用AMFusion时，普通残差与二次残差在两个Huang任务上都比原始TabM的RMSE差，五种子方向一致；二次项虽可弥补部分残差退化，却没有使这两个纯主干模型超过原始TabM。外部受体任务不支持残差或二次项的普适独立优势。冻结候选仍按测试前指定版本保留，未利用这些测试结果改选模型。',
'Production上最终候选为本组预设方法中平均RMSE最低，并在五个种子上优于原始TabM与Fit4Function作者架构复现。该结果支持本协议下的预测改进；不能代替更充分的超参数搜索、全新盲测或生物实验验证。',
'','## 机制、消融与复杂度的解释边界','','二次修正系数、实际激活曲线和幅度比复用已核对的五个真实最终候选检查点；第二/三层二次项与ReLU的L2幅度比均值约0.826/0.717，第三层负系数比例约81.6%。它不是纯粹的微小特征增强：部分通道放大，部分压缩或进入非单调区间。推理置零导致大幅退化只表明已训练权重的共同依赖，不能代替重训消融，也不是新的生物学因果证据。',
'主干控制、完整三因素、激活对照和容量匹配共119条历史结果引用与相应唯一检查点已归档。含谱编码的旧容量对照不是最终无谱模型的严格同条件容量对照；最初失活的ReLU容量控制及修复后的结果都保留。各表注明开发集、种子数和结构背景，不与正式测试指标混为一谈。',
'主模型766310个参数。复杂度表分别报告神经参数/线性系数、树节点、训练计时范围及CPU/GPU推理。历史训练时间不是本次统一负载的重测；传统算法fit时间和神经训练含验证/写盘时间不能直接用于宣称严格加速比。推理均在训练结束后用固定512条训练输入、5次预热及20次计时测量。',
'相对原始TabM，最终候选增加18374个参数（约2.46%）；在AMFusion＋普通残差背景下，二次项本身增加1024个参数。本批Production的512条GPU推理均值由约4.448毫秒增至7.923毫秒，预测收益伴随推理开销，不宣称更快。详细设备、计时和逐种子变异见复杂度表。',
'105个神经网络结果都有完整的已保存验证轨迹且指标均为有限数；其中101个记录了训练损失，记录值均有限。另4个历史LSTM检查点没有训练损失轨迹，按缺失报告，不补造。有限值检查不等于证明收敛；最终候选在Production上的RMSE种子SD也高于原始TabM，不宣称更低的训练随机性。',
'Fit4Function对照为作者140/20两层LSTM架构复现，使用已验证的历史hard-sigmoid门；采用项目统一划分与验证早停，不宣称完全复现原文发表指标。传统和深度基线均为预先固定配置，没有等预算超参数搜索；不能凭本表宣称优于所有充分调优方法或达到通用SOTA。',
'Huang两任务均从头训练，测试过滤条件与项目历史划分保持不变，结论适用于检测到的变体。它们来自同一研究，不作为两项独立研究，也不属于零样本迁移。',
'所有负结果保留；不根据此次测试重新选择架构、模块、种子或超参数。未进行显著性检验，不声明未经支持的显著性。','',
'## 文件入口','','- MAIN_RESULTS.md：Production全部方法五指标主表。','- GENERALIZATION_RESULTS.md：Huang全部六模型五指标表。','- test_per_seed.csv / test_summary.csv：全部120单元与均值、样本SD。','- PAIRED_RESULTS.md / paired_per_seed.csv / paired_summary.csv：全部配对比较。','- COMPLEXITY.md / complexity_per_seed.csv：参数、树节点、训练与推理时间。','- ABLATION_TABLES.md / historical_ablation/：旧消融、原始失败和检查点。','- evaluation/：每个模型/种子的逐样本NPZ、CSV.gz和指标。','- paired_samples/、error_distribution_per_seed.csv、error_by_training_label_quintile.csv：配对逐样本误差及分布。','- figures/：八组图，每组SVG/PDF/PNG；机制数据在mechanism/。','- FINAL_MODEL_CONFIG.json / protocol.json / checkpoint_seal.json：冻结配置与权重清单。','- TEST_HISTORY_AUDIT.md：历史测试使用披露。']
(W/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
allrows=pd.read_csv(W/'test_per_seed.csv');lines=['# 全部120个正式测试结果','','|任务|模型|种子|样本数|RMSE|MAE|R²|Pearson|Spearman|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for r in allrows.to_dict('records'):lines.append('|'+ '|'.join([r['task'],LABELS[r['model']],str(r['seed']),str(r['n'])]+[f'{r[c]:.6f}' for c in METRICS])+'|')
(W/'ALL_TEST_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
save(W/'REPORT_COMPLETE.json',dict(status='WRITTEN_PENDING_FINAL_QA',cells=len(allrows),candidate_unchanged=True,all_results_reported=True))
print('OBJECTIVE REPORT WRITTEN')
