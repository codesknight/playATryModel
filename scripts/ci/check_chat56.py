import copy  # 构造错误标签，检查真实拒绝能力。
import json  # 读取审阅和冻结版本。
import sys  # 导入正式构建和验证函数。
from pathlib import Path  # 定位项目。
ROOT = Path(__file__).resolve().parents[2]  # 工作目录无关。
sys.path.insert(0, str(ROOT / "scripts/experiments"))  # 导入不训练。
from prepare_general56 import build, verify_new, primary, normalize, DIRECTORY  # 同一正式数据路径。
from prepare_chat_corpus import sha  # 核对字节与模型不变。
manifest = build()  # 再次构建必须与冻结版本逐字节相同。
def read(name):  # 读取本课完整会话。
    return [json.loads(line) for line in (DIRECTORY / name).read_text(encoding="utf-8").splitlines()]  # 不打开测试正文。
train, validation, combined = read("new_train.jsonl"), read("new_validation.jsonl"), read("general_train.jsonl")  # 三个用途明确区分。
assert len(train) == 244 and len(validation) == 60 and len(combined) == 355, "冻结规模改变"  # 304新会话来自112组。
assert {r["group_id"] for r in train}.isdisjoint({r["group_id"] for r in validation}), "新情境组泄漏"  # 跨类别变体也同组。
heldout = validation + read("general_validation_old.jsonl") + read("tasks_validation_old.jsonl")  # 三份留出范围。
assert {normalize(primary(r)) for r in combined}.isdisjoint({normalize(primary(r)) for r in heldout}), "精确首问泄漏"  # 不把共同追问当独立首问。
families = {}  # 按情境合并所有四类变体。
for row in train + validation:  # 所有新行均核验。
    verify_new(row)  # 作者卡片和受控事实的检查范围不同。
    if "facts" in row:  # 只有情境记录共享四类任务。
        families.setdefault(row["group_id"], set()).add(row["family"])  # 记录实际类别。
assert len(families) == 64 and all(len(f) == 4 for f in families.values()), "情境变体覆盖错误"  # 不是256个独立情境。
for family in ("grounded_qa", "field_extract", "memory_name", "memory_update"):  # 反例必须击中真实内容约束。
    row = copy.deepcopy(next(r for r in train if r["family"] == family))  # 不修改正式文件。
    row["messages"][-1]["content"] = json.dumps({"姓名": row["facts"]["name"], "地点": "错误地点"}, ensure_ascii=False) if family == "field_extract" else "错误标签"  # 提取题使用合法JSON中的错误值，不能只测试解析失败。
    try:  # 验证器必须拒绝错误结果。
        verify_new(row)  # 不只是拿正确标签测试自己。
    except (AssertionError, ValueError):  # 正确拒绝。
        pass  # 继续下一族。
    else:  # 错误监督不能悄悄进入训练。
        raise AssertionError("错误标签被接受：" + family)  # 有意义的内容反例。
row = copy.deepcopy(next(r for r in train if r["family"] == "memory_name"))  # 元数据与答案共同被篡改也不能通过。
row["facts"]["name"] = row["messages"][-1]["content"] = "从未出现的新名字"  # 与第一轮输入冲突。
try:  # 必须依据真实输入核验。
    verify_new(row)  # 不能仅比较两份相同错误元数据。
except AssertionError:  # 正确识别事实与输入不同。
    pass  # 正式数据保持。
else:  # 失去输入约束就会产生假核验。
    raise AssertionError("元数据与答案同错未被拒绝")  # 防止循环自证。
audit = json.loads((DIRECTORY / "audit_old_train.json").read_text(encoding="utf-8"))  # 全部原组审阅决定。
assert len(audit["reviews"]) == 91 and audit["decisions"] == {"hold": 5, "keep": 77, "rewrite": 9}, "审阅覆盖错误"  # 117变体不冒充117独立审阅。
assert any("不能保证" in r["messages"][-1]["content"] for r in train), "把合理能力边界当拒答删掉了"  # 关键词不是自动拒绝规则。
for kind in ("general", "tasks"):  # 原验证保持字节及摘要。
    original = ROOT / "data/chat55" / (kind + "_validation.jsonl")  # 同一旧尺子。
    copied = DIRECTORY / (kind + "_validation_old.jsonl")  # 新数据只复制，不重写正文。
    assert original.read_bytes() == copied.read_bytes() and sha(copied.read_bytes()) == manifest["old_validation_sha256"][kind], "原验证改变"  # 不换容易题。
previous = json.loads((ROOT / "docs/training_runs/lesson55.json").read_text(encoding="utf-8"))  # 本课不应更新模型。
assert sha((ROOT / "model/lesson55/chat_fp16.pt").read_bytes()) == previous["artifacts"]["chat_fp16.pt"]["sha256"], "本课意外改写模型"  # 明确没有训练进展。
assert manifest["stage"] == "data_preparation_only_no_model_updates", "本课范围改变"  # 数据准备不冒充聊天改善。
print("91原组审阅、304新会话、整情境隔离、错误标签拒绝、原验证与模型保持检查：通过")  # 不宣称数据已带来模型效果。
