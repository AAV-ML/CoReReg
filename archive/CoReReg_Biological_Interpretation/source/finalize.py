from pathlib import Path
import json,hashlib,shutil,zipfile,platform,importlib.metadata as md
import pandas as pd
from PIL import Image
O=Path(__file__).resolve().parents[1];ROOT=O.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
source=ROOT/'CoReReg_Fit4Function_Final/src/model.py'
shutil.copy2(source,O/'source/frozen_model_reference.py')
environment={'python':platform.python_version(),'platform':platform.platform(),'packages':{p:md.version(p) for p in ['numpy','pandas','scipy','torch','matplotlib','tabm']}}
(O/'protocol/analysis_environment.json').write_text(json.dumps(environment,indent=2),encoding='utf8')
assert len(list((O/'runs').glob('*/*/*/complete.json')))==105
assert len(list((O/'runs').glob('*/am_quadratic/*/grid_complete.json')))==35
grid=pd.read_csv(O/'results/residue_pairs_all_5600.csv');assert len(grid)==5600
summary=json.loads((O/'results/summary.json').read_text())
assert summary['experimental_quartets']==0 and summary['max_validation_replay_RMSE_difference']<1e-7
figurechecks=[]
for p in sorted((O/'figures').glob('*.svg')):
 text=p.read_text(encoding='utf8');assert '<text' in text
 png=p.with_suffix('.png');pdf=p.with_suffix('.pdf');assert pdf.stat().st_size>1000
 with Image.open(png) as im:
  assert min(im.info['dpi'])>590
  figurechecks.append({'figure':p.stem,'pixels':im.size,'dpi':im.info['dpi'],'svg_text_elements':text.count('<text')})
assert len(figurechecks)==12
(O/'protocol/figure_export_checks.json').write_text(json.dumps(figurechecks,indent=2),encoding='utf8')
pair=pd.read_csv(O/'results/pair_summary.csv').groupby(['task','model']).normalized_rms_mean.mean().unstack().reindex('Production Production2 HepG2_bind HepG2_tr THLE_bind THLE_tr Liver'.split())
pair.to_csv(O/'results/all_model_mean_interaction.csv')
table='| 任务 | TabM | AMFusion + TabM | CoReReg |\n| --- | --- | --- | --- |\n'
for task,row in pair.iterrows():table+=f'| {task} | {row.tabm:.3f} | {row.am_tabm:.3f} | {row.am_quadratic:.3f} |\n'
report=O/'生物学解释分析报告.md';s=report.read_text(encoding='utf8')
marker='## 8. 对照模型及统计口径补充'
if marker in s:s=s.split(marker)[0]
s+='\n'+marker+'\n\n三个模型全部21对的标准化交互强度均值如下。TabM自身也产生非加性响应；数值增加只表示函数非加性增强，不能独立证明机制更准确。\n\n'+table
s+='\n计算口径：先对每套供体的512个背景计算RMS，再平均两次供体结果，最后平均五种子；不是将所有差分合并后开平方。种子标准差采用ddof=1。组合区间为均值 ± t(0.975,4)×SD/√5，只描述固定数据与背景下训练随机性的差异；依赖种子独立及近似正态假设，不包含数据抽样、实验测量或探索性位置选择的不确定性，未作多重比较校正。未进行或宣称生物学协同显著性检验。\n\n门控权重是训练得到的全局静态权重，不能解释为输入依赖的生物学贡献比例。注意力对齐相关仅有7个位置或21个位置对，采用描述性解释。所有验证标签关联来自同源文库，不作为独立外部验证。\n'
report.write_text(s,encoding='utf8')
(O/'README.md').write_text('''# CoReReg 生物学解释材料

入口：`生物学解释分析报告.md`；可用于论文的简短客观表述：`论文补充段落.md`。

本次为冻结检查点的事后解释分析，不训练、不调参、不改变划分、不读取测试文件。七任务 × TabM / AMFusion+TabM / CoReReg × 种子42–46，共105个检查点。完整模型为One-hot → AMFusion → 通道自适应二次残差TabM，766,310参数。

## 文件

- `results/position_summary.csv`：位置置换重要性、五种子均值与样本标准差。
- `results/pair_summary.csv`：全部21个位置对的二阶预测差分RMS及排序稳定性。
- `results/single_residue_summary.csv`：位置×残基响应和真实验证样本支持量。
- `results/residue_pairs_all_5600.csv`：事后选取的14个位置对全部组合，保留正负结果、种子SD与描述性区间。
- `results/grid_observational_agreement.csv`：模型交互与未经背景匹配的观测关联对照。
- `results/experimental_quartet_support.csv`：真实同背景2×2组合检查；各任务均为0。
- `results/attention_functional_alignment.csv`：注意力与扰动解释的一致程度。
- `results/checkpoint_and_intervention_105.csv`：检查点哈希、验证指标复现及推理绕过AMFusion结果。
- `runs/`：各单元原始预测、置换、注意力及替换响应；NPZ中的序列为numpy对象数组，仅在信任本地文件时允许pickle读取。
- `protocol/`：冻结分析协议、抽样索引、模型哈希、环境和图形核查。
- `source/analyze.py`：推理分析；依赖原项目的既有检查点和开发集，已完成项自动跳过。
- `source/summarize.py`：从已有推理输出生成汇总。
- `source/report_figures.py`：Python绘制12套图与主体报告。
- `source/finalize.py`：核查、补充方法说明、打包。重新绘图后应再次运行此脚本。
- `source/frozen_model_reference.py`：实际模型源码的未修改副本；依赖TabM包，版本见环境文件。
- `figures/`：Bio1–Bio6（Bio4有七个任务版本）；SVG可编辑文字、PDF矢量、600dpi PNG及预览。

复现路径以项目根目录为基准。完整推理需要保留原项目目录结构与GPU；重新汇总绘图仅需要现有runs及开发验证CSV。权重不复制入包，原始路径见analyze.py，SHA256见各complete.json。

主要结论：Production偏重中段，结合任务偏重第7位，转导任务偏重第2位；存在稳定的模型非加性交互及表型特异性残基响应。注意力不是残基接触概率，推理绕过不是重新训练消融，当前数据不足以证明实验上位性。Production2的位置排名较不稳定，部分组合的模型与观测方向冲突，全部保留。

参考依据：Fit4Function原文 doi:10.1038/s41467-024-50555-y；注意力解释方法学 doi:10.18653/v1/N19-1357。完整链接与具体证据见报告。没有修改原论文或完成投稿。
''',encoding='utf8')
(O/'protocol/figure_QA.md').write_text('''# 图形核查

12套预览均已逐一查看：位置/表型谱、21位置对、残基谱、七项任务双残基网格、提示注意力、AMFusion干预。文字与轴标无明显遮挡。已修复Arial的Unicode下标2缺字，改为log2；深色单元格使用白字。

导出核查：每图SVG含可编辑text节点，PDF存在，PNG为600dpi；详见figure_export_checks.json。原始绘图尺寸适合阅读，投稿时需依具体版心调整并复查字号，不声明适配所有期刊。

Bio3灰色表示验证观测<20，不是零效应。Bio4黑点表示组合观测<20；色条双端箭头标出99分位颜色饱和，所有未截断数值均在CSV。各任务色标范围不同，不能仅凭色深跨任务比较。

Bio1/2颜色对应五种子均值。Bio6b误差线为种子样本SD，n=5训练重复，不是生物学重复；其余图为均值或描述性分布。没有显著性星号。所有图均由Python/matplotlib和真实保存数据生成，无示意合成数据、局部图像增强或实验图像修改。

方法补充：pair_summary的RMS为先分供体计算再平均；详见报告第8节。种子区间不能作为未校正的协同筛选检验。
''',encoding='utf8')
state='''

## 冻结模型生物学解释分析完成
已完成CoReReg_Biological_Interpretation：七任务、三模型、五种子105个既有检查点，仅开发验证集，未训练/调参/访问测试。验证RMSE复现最大差1.11e-8。位置置换、21位置对、单残基响应、14个探索性位置对共5600组合、注意力与推理绕过全部保存。Production主要第3位，结合第7位，转导第2位；Production2第7/3位接近。真实验证集匹配背景2×2组合为0；正负模型交互均保留，不能称实验已验证协同。交付报告、12套矢量/高清图、分析源码和ZIP；原论文未覆盖。下一步可据客观结果补充论文讨论，不启动新训练。
'''
for name in ['RESEARCH_STATE.md','EXPERIMENTS.md','PAPER_NOTES.md']:
 p=ROOT/name
 with p.open('a',encoding='utf8') as f:f.write(state)
files=[p for p in O.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest_sha256.csv']
pd.DataFrame([{'path':p.relative_to(O).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)}for p in sorted(files)]).to_csv(O/'manifest_sha256.csv',index=False)
archive=ROOT/'CoReReg_Biological_Interpretation.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(O.rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(ROOT))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'files':len(files)+1,'figures':len(figurechecks),'sha256':sha(archive)},indent=2))
