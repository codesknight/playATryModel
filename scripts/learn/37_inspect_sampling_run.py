import json  # 读取已完成采样对照。
from pathlib import Path  # 从脚本位置确定根目录。
import hashlib  # 核对真实推理文件。
ROOT = Path(__file__).resolve().parents[2]  # 不依赖当前终端目录。
report = json.loads((ROOT / "docs/training_runs/lesson57.json").read_text(encoding="utf-8"))  # 本脚本不导入训练入口。
print("基础来源：", report["pretrain_step"], "实验合计更新：", report["completed_steps"])  # 合计步数不属于任一单模型。
for branch, result in report["branches"].items():  # 两个分支都展示。
    print("分支：", branch, "实际/最佳局部步：", result["completed_steps"], result["best_step"])  # 不能只看获胜分支。
    print("类别曝光：", result["family_record_counts"])  # 看固定槽位是否真的生效。
    for entry in result["history"]:  # 完整固定检查点。
        m = entry["metrics"]  # 三份独立验证范围。
        print("step：", entry["step"], "旧一般CE：", round(m["old_general"]["token_loss"], 6), "新一般宏CE：", round(m["new_general"]["macro_record_ce"], 6), "任务宏CE：", round(m["tasks"]["macro_record_ce"], 6), "分数：", round(entry["score"], 6))  # 指标范围不混用。
    print("最佳导出新一般各类CE：", result["export_validation"]["new_general"]["family_record_ce"])  # 宏平均也不能隐藏单类退化。
    for case in result["export_samples"]["general"]:  # 五个真实一般回答。
        for turn in case:  # 多轮使用本模型自己的上一轮回答。
            print("问：", turn["prompt"], "答：", turn["text"])  # 误答和拒答原样展示。
    print("固定数值任务开发样例通过：", sum(r["passed"] for r in result["export_samples"]["tasks"]), "/10，不是全验证整题准确率")  # 不夸大。
winner = report["best_branch"]  # 依据预先冻结分数。
print("选中分支与局部最佳步：", winner, report["best_step"])  # 不是假定分层一定更好。
for sample in report["branches"][winner]["export_samples"]["new_general"]:  # 选中分支的新开发问题。
    print("新样例类别：", sample["family"], "最终受控检查：", sample["structured_final_passed"])  # 开放卡片不按字符串相等评分。
    for turn in sample["turns"]:  # 展示真实历史中的每一轮。
        print("问：", turn["prompt"], "答：", turn["text"], "停止：", turn["stop_reason"])  # 历史超长也记失败。
file = ROOT / "model/lesson57/chat_fp16.pt"  # 本课选中推理文件。
assert hashlib.sha256(file.read_bytes()).hexdigest() == report["artifacts"][file.name]["sha256"] and file.stat().st_size < 1_000_000_000, "推理文件改变"  # 实际文件版本及上限。
print("推理文件字节数：", file.stat().st_size, "；只读检查，没有追加训练。")  # 不宣称聊天通过。
