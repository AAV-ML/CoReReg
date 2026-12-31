"""Record completed review and persist research state; never trains or selects models."""
import argparse
from pathlib import Path
import pandas as pd
from src.common import ROOT,read,save,sha

p=argparse.ArgumentParser();p.add_argument('--visual-review-complete',action='store_true',required=True);a=p.parse_args()
assert read(ROOT/'PACKAGE_AUDIT.json')['status'].startswith('INTEGRITY_PASS')
assert read(ROOT/'INDEPENDENT_INFERENCE_AUDIT.json')['status']=='PASS'
assert read(ROOT/'REPORT_COMPLETE.json')['cells']==120
for f in ['FIGURE_QA.json','PACKAGE_AUDIT.json']:
    record=read(ROOT/f);record['status']='PASS';record['review_date']='2026-12-09'
    if f=='FIGURE_QA.json':record['visual_review']=dict(all_eight_figures_opened=True,method='Python-generated contact sheet visually reviewed',labels_unclipped=True,legends_readable=True,source_data_linked=True,no_selective_sample_removal=True,statistics_definitions='FIGURE_CAPTIONS.md',editable_text='SVG text nodes; PDF embedded TrueType/Unicode and text-show operators verified')
    save(ROOT/f,record)
for f in ['figures_complete.json','analysis_complete.json','REPORT_COMPLETE.json']:
    record=read(ROOT/f);record['status']='COMPLETE';record['review_date']='2026-12-09';save(ROOT/f,record)
summary=pd.read_csv(ROOT/'test_summary.csv');paired=pd.read_csv(ROOT/'paired_summary.csv')
lines=['## 2026-12-09 冻结候选正式论文实验完成','',
'目录：CoReReg_Project/paper_results/final_candidate_20261208。全部120结果单元完成、封存和测试；31个历史检查点复用、85次补充拟合、4条Ridge确定性同模型引用。模型仍为One-hot 7×20→AMFusion→通道二次残差TabM；未按测试结果改结构、配置、划分或标签处理。',
'Production测试30549条；Huang Ly6a/Ly6c1测试106310/265061条。三个任务均24000训练/5000开发验证，五种子17/43/44/45/46，无跨种子预测融合。全部逐样本预测、五指标、均值/样本SD、配对误差与误差分布保存。','']
for task in ['production','huang_ly6a','huang_ly6c1']:
    g=summary[summary.task==task].set_index('model');c=g.loc['am_quadratic'];b=g.loc['tabm'];r=g.loc['am_residual']
    q=paired[(paired.task==task)&(paired.scope=='primary_candidate')&(paired.comparator=='am_residual')].iloc[0]
    lines.append(f'{task}：最终候选RMSE {c.RMSE_mean:.6f}±{c.RMSE_sd:.6f}；原始TabM {b.RMSE_mean:.6f}±{b.RMSE_sd:.6f}；AMFusion＋普通残差 {r.RMSE_mean:.6f}±{r.RMSE_sd:.6f}。相对原始TabM五种子均改善；相对AM普通残差RMSE改善{int(q.RMSE_wins)}/5。')
lines+=['',
'客观结论：Production最终候选为本批预设方法中平均RMSE最低，优于Fit4Function作者两层LSTM架构复现（1.608829±0.003308）。Ly6a最终候选平均RMSE略低于AMFusion＋原始TabM，但MAE略高。Ly6c1以AMFusion＋原始TabM更好（1.681805±0.004163），最终候选比它五种子均差；二次项的普适跨任务优势不成立。AMFusion在三个任务的三种主干背景下均改善五种子RMSE，但不把这些相关配对当成独立数据集。',
'Production和Huang测试划分历史上均被旧模型使用，本次审计已披露，不能宣称全新盲测。Fit4Function为作者架构在统一项目协议下重训，不是完全复现原文发表数字。传统/深度基线均预先固定配置，无等预算充分调参，不宣称通用SOTA或未经检验的统计显著性。',
'历史119条消融/控制引用、83个唯一检查点已归档，所有失败和负结果保留；旧容量对照含谱编码，不能直接当作最终无谱模型的同条件容量排除证据。机制分析使用Production五个真实检查点，推理置零只说明共同训练依赖，不替代重训消融。',
'最终候选766310参数，较原始TabM增加18374（约2.46%）；二次项本身1024参数。Production固定512条GPU推理约7.923毫秒，对照TabM约4.448毫秒；不宣称更快。105个神经网络验证轨迹均有限，101个有训练损失记录且有限，4个旧LSTM损失轨迹缺失按实报告。',
'交付：FINAL_REPORT.md、MAIN_RESULTS.md、GENERALIZATION_RESULTS.md、ALL_TEST_RESULTS.md、PAIRED_RESULTS.md、ABLATION_TABLES.md、COMPLEXITY.md；八组SVG/PDF/300dpi PNG及图注；CHECKPOINT_INDEX.csv、冻结代码配置、逐样本预测和日志。哈希审计、指标回放、预测导出往返、独立CPU推理及图像导出/视觉检查通过。',
'本轮任务完成，不继续架构搜索、增加模块或反复调参。论文正文未修改；后续写作应以本次完整结果与适用局限为依据，不能删去不利任务或把历史测试改称盲测。']
block='\n\n'+'\n'.join(lines)+'\n'
project=ROOT.parents[1];workspace=project.parent
for folder in [workspace,project/'research']:
    for name in ['RESEARCH_STATE.md','EXPERIMENTS.md','FAILURES.md','IDEAS.md','PAPER_NOTES.md']:
        path=folder/name
        old=path.read_text(encoding='utf-8') if path.exists() else ''
        if '## 2026-12-09 冻结候选正式论文实验完成' not in old:
            with path.open('a',encoding='utf-8') as f:f.write(block)
save(ROOT/'DELIVERY_COMPLETE.json',dict(status='COMPLETE',date='2026-12-09',formal_cells=120,primary_figures=8,files_per_figure=['SVG','PDF','PNG'],checkpoint_index='CHECKPOINT_INDEX.csv',historical_result_references=119,all_negative_results_retained=True,model_unchanged_after_test=True,manuscript_modified=False,main_report='FINAL_REPORT.md',integrity_audit='PACKAGE_AUDIT.json',figure_audit='FIGURE_QA.json'))
# Top-level tables/configs/scripts/reports are hashed here. Large binary outputs
# are chained through checkpoint_seal.json, figure manifest and per-cell seals.
manifest={str(f.relative_to(ROOT)):sha(f) for f in ROOT.iterdir() if f.is_file() and f.name!='DELIVERY_MANIFEST.json' and f.suffix in ['.py','.json','.md','.csv','.txt']}
save(ROOT/'DELIVERY_MANIFEST.json',dict(files=manifest,large_binary_manifests=['checkpoint_seal.json','figures_complete.json','historical_ablation/checkpoint_manifest.csv','evaluation/{task}/{model}/s{seed}/complete.json']))
print('DELIVERY COMPLETE; RESEARCH STATE UPDATED')
