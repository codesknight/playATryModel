import json  # 读取已冻结的一般问答数据与审阅决定。
import sys  # 复用项目原有编码工具。
from pathlib import Path  # 从脚本位置确定项目路径。
ROOT = Path(__file__).resolve().parents[2]  # 不受终端当前目录影响。
sys.path.insert(0, str(ROOT / "scripts/experiments"))  # 导入不会构建数据或启动训练。
from prepare_chat_corpus import sha  # 校验固定字节。
from sft_batches import load_tokenizer, encode_dialogue  # 查看真实助手目标。
from prepare_general56 import verify_new  # 受控标签按资料核验。
directory = ROOT / "data/chat56"  # 新数据不覆盖旧文件。
manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))  # 冻结的统计与来源。
for name, digest in manifest["files"].items():  # 所有本课派生文件都要核对。
    assert sha((directory / name).read_bytes()) == digest, "数据版本改变：" + name  # 不沿用过期审阅。
audit = json.loads((directory / "audit_old_train.json").read_text(encoding="utf-8"))  # 每个原组均有决定。
print("原训练组审阅决定：", audit["decisions"])  # keep、rewrite、hold分开。
print("上下文标签：", audit["context_tags"])  # 缺材料的澄清不等于无故拒答。
print("旧措辞信号：", audit["signals_before"])  # 会话命中数，不是错误率。
print("派生旧样本信号：", audit["signals_after"])  # 下降不能证明模型将改善。
for name, stats in manifest["stats"].items():  # 不把原组量等同于记录量。
    print(name, "会话/组/助手目标：", stats["records"], stats["groups"], stats["assistant_targets"], "最长输入：", stats["max_input_tokens"])  # 不超过256。
    print("  类别：", stats["families"])  # 观察真实类别分布，不能只看总数。
for kind in ("general", "tasks"):  # 两类旧验证都不改。
    file = directory / (kind + "_validation_old.jsonl")  # 复制字节，不重新划分。
    assert sha(file.read_bytes()) == manifest["old_validation_sha256"][kind], "旧验证改变"  # 保留跨阶段比较依据。
rows = [json.loads(line) for line in (directory / "new_train.jsonl").read_text(encoding="utf-8").splitlines()]  # 只展示训练样例。
sample = next(r for r in rows if r["family"] == "memory_update")  # 看一次地点更正如何体现在真实目标中。
verify_new(sample)  # 时间保持、地点采用更正值。
for message in sample["messages"]:  # 展示完整多轮，不剪掉问题。
    print(message["role"] + "：", message["content"])  # 所有前文都能影响后续预测。
tokenizer = load_tokenizer()  # 使用原6400词BPE。
x, y, ids, flags = encode_dialogue(sample["messages"], tokenizer)  # 用户目标忽略，但用户输入保留。
print("样例输入token：", len(x), "有效目标：", sum(t != -100 for t in y))  # 不把PAD或用户标签计入损失。
print("参与损失的正文：", tokenizer.decode([t for t in y if t != -100], skip_special_tokens=False))  # 三次真实助手回答均监督。
print("旧验证原字节、全量文件摘要与多轮标签检查：通过；本课没有追加训练，新数据尚未证明能改善聊天。")  # 不冒充模型评估。
