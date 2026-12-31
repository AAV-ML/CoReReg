# CoReReg: frozen manuscript code

One-hot 7×20 → AMFusion → channel-adaptive quadratic-residual TabM → scalar regression.
766,310 parameters; 32 native TabM members, whose predictions are averaged within one checkpoint.
The five training seeds are **42, 43, 44, 45, 46**, not a five-model prediction ensemble.

## 内容 / Contents

|路径|用途|
|---|---|
|coreg/model.py|与最终实验源码逐字一致的 AMFusion、二次残差及完整模型|
|coreg/fit4function.py|Fit4Function 双层 LSTM 架构移植版，保留来源说明|
|predict.py|可移植推理入口；使用已取得的可信最终模型检查点|
|check_model.py|CPU结构检查，不训练、不读取研究数据|
|archive/CoReReg_Fit4Function_Final|六项扩展任务原训练、评价、队列与冻结协议|
|archive/CoReReg_Fit4Function_Seed42|七项任务种子42原训练与评价代码|
|archive/CoReReg_Project/paper_results/final_candidate_20261208|Production历史训练、消融依赖和评价源代码|
|archive/CoReReg_Biological_*|验证解释和固定方法测试复核的原脚本、协议|
|configs/paper_model.json|当前论文配置摘要；原协议另存，不改写历史种子|
|results|175项正式结果、配对统计、数据规模和种子敏感性|
|data/splits|七任务原划分的序列SHA256、row_id和集合归属，无重新划分|
|paper_figures|8套论文数据图的绘图代码及已有CSV|
|third_party|TabM 0.0.3源码参考、原许可与元数据|

七项表型为 Production、Production2、HepG2_bind、HepG2_tr、THLE_bind、THLE_tr、Liver；各任务独立训练，不是多任务联合学习。
五个主要对照为 LSTM、TabM、AMFusion+TabM、AMFusion+普通残差TabM、CoReReg。

## 安装与检查

Python 3.11；原实验使用PyTorch 2.7.1+cu128、单张RTX5060 Laptop GPU。
先按硬件安装对应PyTorch构建，再安装依赖；CPU可用于结构检查和预测。

```bash
python -m pip install -r requirements.txt
python check_model.py
python predict.py --input sequences.csv --checkpoint best.pt --output predictions.csv --device cpu
python paper_figures/source/biology_paper_figures.py
```

输入CSV须含AA列，每条恰好7个标准氨基酸。输出维持训练标签尺度，不再次取对数，也不反变换。
绘图需Arial字体；如本机缺失，可自行安装或配置等价字体。预测包装入口为本次整理新增，模型定义与权重加载映射来自原实现。

## 训练复现边界（请先阅读）

这是**原实验代码归档与模型使用包**，不是已经验证的一键从零复现实验环境。未附大型检查点、原始标签和完整历史训练目录。
archive中的代码和原协议保持不变，含历史路径、数据哈希与检查点复用要求。直接运行原注册/队列脚本会因缺少这些依赖而失败，不应删除校验来强行运行。
恢复原数据、目录和协议依赖后，扩展任务的worker.py通过 `--index` 选择protocol.json中的任务；先阅读对应run_queue.py及src/common.py。
Production旧归档还含种子17、Huang和早期基线，用于保留来源；当前正文只使用results/main_175.csv指定的七任务与42–46种子，不能把旧协议全部单元混入主结果。

Production固定24000训练、5000验证、30549测试；其他六任务沿用原固定80/10/10划分，具体整数和标签处理见results/datasets.csv。
官方扩展数据来源为Fit4Function的fit4function_library_screens.csv，标签已log2，逐表型去除非有限标签；不得与multifunction_library.csv混同。
data/splits使用序列哈希标识原划分，不能据此推断缺失的原标签。原Production预处理应结合作者提供的原保存表与历史记录核实。

## 机制与归属

AMFusion为AMFormer加乘提示注意力的序列适配，含4头×8通道、静态分支门、前馈变换与残差；不是输入条件动态门控。
TabM原生共享参数集成来自已有工作。第二、三隐藏块采用
`h_next = h + Dropout(ReLU(z) + a_channel * ReLU(z)^2)`；通道系数零初始化，两块共1024个系数。
保留原AMFusion LayerNorm；未新增主干归一化。条件理化谱编码不属于冻结最终模型。

1. TabM, ICLR 2025: https://github.com/yandex-research/tabm
2. Arithmetic Feature Interaction Is Necessary for Deep Tabular Learning, AAAI 2024: https://doi.org/10.1609/aaai.v38i10.29033
3. Fit4Function, Nature Communications 2024: https://doi.org/10.1038/s41467-024-50555-y ; https://github.com/vector-engineering/fit4function

本包保留第三方署名和许可。项目整体尚未选择开源许可证；上传GitHub不自动授予额外使用许可，请作者决定后添加LICENSE。
本次仅整理、语法检查和结构检查，没有训练、调参、重新选择候选或上传远端。
