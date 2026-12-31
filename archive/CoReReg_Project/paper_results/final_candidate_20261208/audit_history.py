from pathlib import Path
import json,shutil,hashlib
import numpy as np
import torch
from src.fit4function import Model
from src.common import ROOT,save,sha,read
W=ROOT;P=W.parents[1]
with np.load(W/'data/production/test.npz') as z:ids=z['row_id'].copy();aa=z['AA'].copy()
with np.load(P/'experiments/data_new_tabm_test_v22/test_predictions.npz') as z:old=z['test_original_ids'].copy()
assert len(ids)==30549 and np.array_equal(ids,old)
sources=[P/'experiments/data_new_tabm_test_v22/REPORT.md',P/'experiments/data_new_tabm_test_v22/test_access_started.json',P/'experiments/data_new_tabm_test_v22/protocol.json',P/'experiments/canonical20_20261126/test_access.json',P/'experiments/canonical20_20261126/protocol.json',P/'experiments/paper_stage2_mechanism_20261208/DECISION.json']
evidence=[]
for i,p in enumerate(sources):
    dest=W/'provenance/test_history'/f'{i:02d}_{p.name}';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    evidence.append(dict(source=str(p),copy=str(dest.relative_to(W)),sha256=sha(p)))
save(W/'TEST_HISTORY_AUDIT.json',dict(status='PASS',n_production_test=30549,identical_ordered_ids_to_historical_v22=True,
  historical_test_evaluation_confirmed=True,never_used_blind_test=False,direct_test_based_selection_of_current_candidate='No evidence in saved selection code; current candidate fixed by user from stage2 development results before this formal evaluation.',
  historical_selection_limit='Prior test metrics were visible before later development cycles. Recorded within-run selection used validation, but indirect influence on long-term research cannot be ruled out. Do not claim test never participated in the development process.',
  huang='Both archived Huang test partitions were also evaluated by older canonical20 models. Current evaluation is fixed-candidate replication on historical partitions, not newly unseen test data.',
  target_arrays_parsed_by_this_audit=False,evidence=evidence))
z=np.load(W/'provenance/fit4function/reference_parity_fixture.npz');m=Model().eval()
with torch.no_grad():
    for p,k in [(m.first.K,'w0'),(m.first.U,'w1'),(m.first.b,'w2'),(m.second.K,'w3'),(m.second.U,'w4'),(m.second.b,'w5'),(m.fc.weight,'w6'),(m.fc.bias,'w7')]:
        v=z[k].T if k=='w6' else z[k];p.copy_(torch.tensor(v))
    pred=m(torch.tensor(z['x'])).numpy()
error=float(abs(pred-z['expected']).max());assert error<2e-5
save(W/'FIT4FUNCTION_AUDIT.json',dict(status='PASS',fixture_sha256=sha(W/'provenance/fit4function/reference_parity_fixture.npz'),max_prediction_error=error,n_reference_sequences=32,
 description='Local archived official-HDF5 parity fixture; architecture and gate semantics checked. Main baseline uses separately trained seeds, not the original pretrained checkpoint.',
 official_code='https://github.com/vector-engineering/fit4function/blob/main/utils_f4f.py',deviation='Unified train/development split and validation-RMSE early stopping replace author loss-ratio stopping. Do not call this exact published-metric replication.'))
text='''# 测试集历史使用审计

结论：Production的30,549条样本是历史复用测试集，不能称为全新盲测或从未参与研发过程的独立证据。

1. 将当前归档test.npz中的row_id与旧v22测试预测中的test_original_ids逐行比较，30,549条ID及顺序完全一致。审计只读取序列和ID，未解析目标数组。
2. v22已有九个检查点的测试预测和结果；其报告明确承认测试标签已被访问。后来的canonical20批次也保存了测试访问时间、逐种子测试指标和跨任务评估。
3. 已保存的批次协议与选点代码声明以验证RMSE选择检查点，先封存再测测试集。未找到当前最终候选按测试指标选出的证据；当前候选由用户根据第二阶段开发结果预先指定。
4. 但历史测试结果在后续多轮研发之前已经可见，无法排除对研究方向、比较对象或停止决策的间接影响。因此不能将“某一批次只按验证选点”扩大成“整个研发从未受测试信息影响”。
5. Huang两个历史划分也曾用于旧模型测试。新结果应称为固定模型在既有外部任务划分上的重训评价，不能称为从未见过的全新盲测，也不能称为零样本迁移。

本批措施：预先保存120单元计划、代码/数据/超参数哈希；先完成所有缺失训练，封存所有检查点，再统一打开测试目标评价。不得按测试结果改变结构、参数或主候选。最终论文应在实验设置与局限中保留上述披露。

机器可读证据与源文件哈希见TEST_HISTORY_AUDIT.json；原始证据副本在provenance/test_history。该清单证明至少这些历史访问，不冒充完整逐次访问日志。
'''
(W/'TEST_HISTORY_AUDIT.md').write_text(text,encoding='utf-8')
brief='''

## 2026-12-08 正式论文实验：最终候选已按用户授权冻结，执行中
用户明确将最终候选改为One-hot→AMFusion→通道二次残差TabM，去掉谱编码的必要地位，停止结构搜索与调参。独立代码和冻结配置保存于CoReReg_Project/paper_results/final_candidate_20261208；766310参数，20种氨基酸、7位点、32原生成员，既有训练/标签/划分不变。
计划120个结果单元：Production12方法各5种子；Huang Ly6a/Ly6c1各6种TabM/残差/二次×有无AMFusion，各5种子17/43/44/45/46。31个历史检查点已严格重放复用；85次缺失拟合；Ridge确定性模型只拟合一次，额外4行明确标为同一模型引用，不能冒充5次随机实验。无跨种子预测融合。
Production基线预设Ridge、随机森林、HistGradientBoosting、MLP、CNN及Fit4Function作者两层LSTM架构复现。作者架构验证使用历史官方权重数值一致性fixture；采用项目统一划分和验证早停，不谎称完全复现原论文发表指标。独立模型六结构×五种子与旧实现初始化/预测逐位一致审计通过。
历史测试审计：当前30549条Production测试ID与v22已用测试逐行完全一致；canonical20也曾测试。已记录按验证选点，但长期研发已看到旧测试结果，无法排除间接影响，绝不能称为全新盲测。Huang也属历史测试划分。当前批所有120检查点封存前不计算测试指标。
GPU训练由该目录train.py执行，逐轮保存可恢复状态，1800秒分段恢复；不按结果删除实验。完成后执行正式测试、逐样本误差和配对分析、机制/散点/误差图、参数/时间/稳定性表；汇总旧消融不重新训练。论文正文尚未修改。
'''
for base in [P.parent,P/'research']:
    for name in ['RESEARCH_STATE.md','IDEAS.md','EXPERIMENTS.md','FAILURES.md','PAPER_NOTES.md']:
        p=base/name;s=p.read_text(encoding='utf-8')
        if '正式论文实验：最终候选已按用户授权冻结，执行中' not in s:p.write_text(s+brief,encoding='utf-8')
print('TEST HISTORY AND F4F ARCHITECTURE AUDITS PASS',error)
