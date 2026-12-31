from pathlib import Path
import json,hashlib,zipfile,shutil,platform,importlib.metadata as md
import pandas as pd
from PIL import Image
O=Path(__file__).resolve().parents[1];ROOT=O.parent;V=ROOT/'CoReReg_Biological_Interpretation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
summary=json.loads((O/'results/confirmation_summary.json').read_text())
assert len(list((O/'runs').glob('*/*/*/complete.json')))==105
assert len(list((O/'runs').glob('*/am_quadratic/*/grid_complete.json')))==35
freeze=json.loads((O/'protocol/pre_test_freeze.json').read_text(encoding='utf8'))
assert all(sha(V/name)==value for name,value in freeze['validation_source_hashes'].items())
assert summary['checkpoint_hashes_match_validation']
ref=O/'validation_reference';ref.mkdir(exist_ok=True)
for name in ['position_summary','position_per_seed','pair_summary','pair_per_seed','single_residue_summary','residue_pairs_all_5600','attention_functional_alignment','checkpoint_and_intervention_105']:
 shutil.copy2(V/'results'/f'{name}.csv',ref/f'{name}.csv')
shutil.copy2(ROOT/'CoReReg_Fit4Function_Final/src/model.py',O/'source/frozen_model_reference.py')
shutil.copy2(ROOT/'prepare_biology_test_confirmation.py',O/'source/setup_provenance.py')
(O/'protocol/environment.json').write_text(json.dumps({'python':platform.python_version(),'platform':platform.platform(),'packages':{n:md.version(n) for n in ['torch','numpy','pandas','scipy','matplotlib','tabm']}},indent=2),encoding='utf8')
checks=[]
for p in (O/'figures').glob('*.svg'):
 assert '<text' in p.read_text(encoding='utf8')
 with Image.open(p.with_suffix('.png')) as im:
  assert min(im.info['dpi'])>590;checks.append({'figure':p.stem,'size':im.size,'dpi':im.info['dpi']})
assert len(checks)==3
(O/'protocol/export_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
(O/'README.md').write_text('''# CoReReg 测试集解释复核

阅读入口：测试集解释复核报告.md。独立保留验证集分析，未覆盖原论文或模型。使用既有冻结模型、相同种子42–46、三个对照架构，在七任务测试集复核。14个候选位置对及7个例子均从验证分析事前冻结，未重选；无训练、调参或模型选择。

## 内容

- protocol/pre_test_freeze.json：测试前固定的范围、候选及验证源码哈希。
- protocol/analysis_protocol.json：推理方法、数量、固定随机数和模型源码哈希。
- protocol/*_sampling.json、*_data.json：抽样索引、测试来源、样本量和数据哈希。
- runs/：105个单元原始推理结果，含全部测试标签/预测、位置置换、位置对差分、注意力、CoReReg单/双残基响应及完成标志；不含权重。
- results/ranking_consistency_21.csv、ranking_per_seed_210.csv：三模型、七任务及逐种子排名一致性。
- results/validation_test_residue_pairs_5600.csv：全部固定候选组合的两集对照，保留正负和低支持结果。
- results/fixed_named_examples_7.csv：此前七个固定例子的复核；未根据测试效果选例。
- results/fixed_grid_consistency_28.csv：每个位置对全部组合及两集支持>=20组合的一致性。
- results/validation_test_single_residues.csv：全部位置×残基响应对照。
- results/attention_alignment_comparison.csv：注意力解释的两集一致性。
- results/experimental_quartet_support.csv：真实测试序列中匹配背景2×2组合数量。
- results/confirmation_summary.json：完成状态与数值复现核查。
- validation_reference/：对照所用验证汇总表副本。
- figures/：三套验证–测试比较图，每套SVG、PDF、600dpi PNG及预览。
- source/analyze.py：仅推理；使用原项目既有权重和数据，自动复用完成项。
- source/summarize.py、compare.py、package.py：汇总、固定对照、报告绘图、打包。setup_provenance.py仅用于保留初始适配过程，不应在完成后重建分析目录。

残基响应中心化仍采用原验证频率，训练标签SD不变。置信区间仅为固定数据上的种子变异，未经多重校正，不用于筛选协同。推理绕过模块不等于重训消融，注意力槽位不是物理残基接触。Production测试历史参与模型探索，不能声称此次为从未接触的独立生物验证。

复现完整推理需要原项目目录、既有权重、CUDA环境；环境版本与每个checkpoint SHA256已保留。无需训练。不包含大型权重或虚拟环境。
''',encoding='utf8')
entry=f'''\n\n## 测试集固定方法解释复核完成\n七任务×三模型×种子42–46，共105个既有检查点；无训练调参。14个位置对/7个既有例子事前冻结，验证频率中心化保持不变。验证首位在{summary['top1_retained']}/7任务保持，固定7例方向保持{summary['named_examples_same_sign']}/7，5600组合符号一致率{summary['all_fixed_grid_sign_agreement']:.4f}。预测复现最大差{summary['max_prediction_replay_difference']:.3g}。报告和ZIP在CoReReg_Biological_Test_Confirmation；Production测试历史暴露已说明，不改论文或模型，不依据测试结果继续选结构/候选。\n'''
for name in ['RESEARCH_STATE.md','EXPERIMENTS.md','PAPER_NOTES.md']:
 p=ROOT/name
 if '## 测试集固定方法解释复核完成' not in p.read_text(encoding='utf8'):
  with p.open('a',encoding='utf8') as f:f.write(entry)
files=[p for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest_sha256.csv']
pd.DataFrame([{'path':p.relative_to(O).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(files)]).to_csv(O/'manifest_sha256.csv',index=False)
archive=ROOT/'CoReReg_Biological_Test_Confirmation.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(O.rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(ROOT))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'summary':summary},indent=2,ensure_ascii=False))
