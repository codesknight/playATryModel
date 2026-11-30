import json  # 读取本课真实训练报告。
import sys  # 导入已有数学检查函数。
from pathlib import Path  # 从脚本定位项目根目录。
ROOT = Path(__file__).resolve().parents[2]  # 不依赖PowerShell当前目录。
sys.path.insert(0, str(ROOT / "scripts/experiments"))  # 导入不会启动训练。
from balanced55_math import check_objective  # CPU小例验证两类权重。
from prepare_chat_corpus import sha  # 校验实际推理文件。
report = json.loads((ROOT / "docs/training_runs/lesson55.json").read_text(encoding="utf-8"))  # 不打开测试正文。
print("加权目标与微批梯度检查：", check_objective())  # 此处没有神经网络参数更新。
for kind in ("general", "tasks"):  # 两类验证独立展示。
    print(kind, "训练/验证条数：", report["data_stats"][kind + "_train"]["rows"], report["data_stats"][kind + "_validation"]["rows"])  # 不把任务数量当一般问答覆盖。
print("预训练来源/SFT完成/最佳SFT步：", report["pretrain_step"], report["completed_steps"], report["best_step"])  # 阶段计数不同。
for entry in report["history"]:  # 不只展示最佳结果。
    print("step：", entry["step"], "一般问答CE：", round(entry["general"]["token_loss"], 6), "任务宏CE：", round(entry["tasks"]["macro_record_ce"], 6), "任务token CE：", round(entry["tasks"]["token_loss"], 6))  # 两种任务平均方式不混用。
print("任务族实际曝光：", report["family_record_counts"])  # 十类均衡轮转。
for case in report["export_samples"]["general"]:  # 最佳文件的真实一般回答。
    for turn in case:  # 多轮追问使用模型自己的历史回答。
        print("问：", turn["prompt"], "答：", turn["text"])  # 错误和拒答也显示。
print("十个固定任务开发样例通过：", sum(x["passed"] for x in report["export_samples"]["tasks"]), "/10；不是全验证整题准确率")  # 不夸大开发样例。
file = ROOT / "model/lesson55/chat_fp16.pt"  # 新文件需在聊天命令明确指定。
assert sha(file.read_bytes()) == report["artifacts"][file.name]["sha256"] and file.stat().st_size < 1_000_000_000, "推理文件改变或超预算"  # 实际字节检查。
print("推理文件字节数：", file.stat().st_size, "；只读检查通过，没有追加训练。")  # 流程成功不等于会聊天。
