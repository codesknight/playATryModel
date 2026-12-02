# playATryModel

从零学习中文语言模型：从 NumPy 字符级 RNN，逐步实现 PyTorch RNN/GRU 和小型因果 Transformer，学习数据处理、训练、评估与优化。下一阶段目标是小于1GB的中文聊天模型。

当前结构为 **30025216参数的RoPE/GQA/SwiGLU Transformer**。基础语言分支已从2020步实际加强至3020步，并准备800条/10类可验证中文任务；[第五十四课](docs/lesson54_language_and_tasks.md)记录三域验证改善和全部续写局限。旧SFT分支仍是2020步基础上的500次微调，约60MB最佳文件选自SFT第100步，第500步过拟合；新3020步基础尚未进行扩大课程的SFT，不能将两条分支计数混加。固定输出仍误答和重复，尚不是可用聊天助手。正式数据与6400词BPE见[第四十八课](docs/lesson48_data_tokenizer_pilot.md)，[第五十三课](docs/lesson53_formal_sft.md)保留聊天入口及失败对照。此前168万参数模型保留在[第四十五课](docs/lesson45_tiny_transformer.md)。

聊天训练从[MiniMind参考路线与预算](docs/chat_training_roadmap.md)及[对话格式练习](scripts/learn/26_chat_sft_format.py)开始，30M已完成首段预训练与正式SFT试验，64M仍为候选；可靠聊天能力仍需扩大训练与严格评估。本轮[问答复盘](docs/lesson45_qa_review.md)保留真实错答与纠正过程。

以下快速体验使用早期已训练的NumPy教学示例：**39,119 个参数，权重约 144 KB，CPU 即可运行**。它主要复现和组合示例语料中的句子，不具备通用问答能力。

## 快速体验

需要 Python 3.10 或更新版本，本地已在 Python 3.13 上运行验证。

在项目根目录执行：

```powershell
python -m pip install -r requirements.txt # 安装 NumPy 依赖。
python scripts/example/generate.py --prompt "小猫" --length 100 # 加载已有权重，续写 100 个字符。
```

重新训练示例模型：

```powershell
python scripts/example/train.py # 使用内置语料训练，覆盖默认示例权重。
```

## 文件结构

```text
model/                  模型权重，仓库保留微型示例权重
scripts/example/tiny_model.py   RNN 结构、反向传播、保存、加载和生成
scripts/example/train.py        训练入口
scripts/example/generate.py     生成入口
scripts/learn/          分块学习练习与下一课的SFT格式演示
scripts/experiments/    已实际训练的PyTorch循环模型、Transformer及预算工具
data/corpus/            四份原始小说文本
data/corpus_processed/  第二课生成的清洗文本
data/chapters/          第四课保存的 JSONL 章节记录
data/splits/            第五课固定的训练、验证、测试集及内容指纹清单
data/vocab/             第六课仅由训练集建立的字符词表
data/transformer45/     新故事、独立分组划分与Transformer词表
data/chat_demo/         两条聊天格式教学样例，不作训练或测评
data/chat48/            正式管线有界语料采样、联合分组、BPE及编号产物
docs/                   使用说明、语料和学习笔记
.github/workflows/      GitHub 自动检查
```

## 学习与文档

- [模型使用说明](docs/README.md)：训练参数、生成参数和能力边界。
- [学习笔记](docs/learning_notes.md)：学习路线、每节任务、实操结果和纠错。
- [语料与清洗结果](data/README.md)：来源线索、清洗规则和复现方法。
- [Git 仓库管理约定](docs/git_workflow.md)：提交、同步、分支和权重管理。

每次先讲解一个小目标，由学习者输入代码并运行，检查通过后记录学习笔记。现有示例不代表学习任务已经完成。

## 当前验证范围

已有本地验证包括：反向传播的数值梯度检查、权重加载、确定性采样、生成长度，以及短训练。当前示例未划分独立验证集和测试集，训练损失不能代表通用语言能力。

GitHub 自动检查覆盖已完成课程的数据复现、梯度、训练保存、固定验证、RNN/GRU与Transformer产物，以及新增SFT格式和候选参数预算。长训练结果主要通过只读检查复核，不在CI重跑。示例短训练写入临时位置。

最新实操：[第五十五课平衡SFT](docs/lesson55_balanced_sft.md)。由预训练3020步重新开始SFT，每组一般问答/任务4:4，实际500更新、最佳200；一般CE5.407→4.717、任务宏CE7.190→1.691。最佳约60MB，但真实回答仍不可靠。使用chat_sft.py时显式指定`--model model/lesson55/chat_fp16.pt`；默认旧分支保持。完整FP32最佳与最后状态通过本课Release交付。

第56课：[一般问答诊断与扩充](docs/lesson56_general_data.md)。完成旧91原组逐项诊断，新增304条原创会话（244训练/60开发验证），候选一般训练355条；保留旧验证字节。运行scripts/learn/36_inspect_general_data.py只读验收，本课没有追加训练，不代表聊天质量改善。

第57课：[一般内部采样SFT对照](docs/lesson57_sampling_comparison.md)。同数据同3020步来源，A均匀/B四槽各500更新，均最佳350，B分数仅低0.002671且旧一般更差；四个受控开发样例通过，通用问答仍失败。总耗时1084秒，超过900秒软时间目标，更新总数1000未超。运行scripts/learn/37_inspect_sampling_run.py只读查看，显式--model model/lesson57/chat_fp16.pt体验选中候选。
