import json  # 读取正式实验，不重新训练。
import sys  # 导入本课训练函数。
from pathlib import Path  # 定位项目根目录。
import numpy as np  # 重建曝光摘要。
ROOT = Path(__file__).resolve().parents[2]  # 不依赖工作目录。
sys.path.insert(0, str(ROOT / "scripts/experiments"))  # 导入不启动训练。
from train_balanced55 import load_data, initial_sampler, select_records, evaluate_component, FAMILIES  # 检查实际训练路径。
from prepare_balanced55 import build, DIRECTORY  # 冻结数据可重建。
from sft_batches import encode_dialogue  # 真实助手目标编码。
from balanced55_math import check_objective  # 微批加权梯度的独立公式检查。
from chat_model import ChatLM, torch  # CPU只读前向。
from prepare_chat_corpus import sha  # 文件摘要。
torch.set_num_threads(2)  # CI不占用CUDA。
print("双精度加权检查：", check_objective())  # 不更新30M模型。
manifest = build()  # 包含所有任务标签核验及验证原文检查。
rows, tokenizer, frozen, pools = load_data()  # 全部文件摘要及跨组件隔离检查。
report = json.loads((ROOT / "docs/training_runs/lesson55.json").read_text(encoding="utf-8"))  # 实际训练记录。
previous = json.loads((ROOT / "docs/training_runs/lesson54.json").read_text(encoding="utf-8"))  # 3020步来源。
assert report["source_sha256"] == previous["artifacts"]["best_train.pt"]["sha256"] and report["pretrain_step"] == 3020, "预训练来源错误"  # 不接旧SFT。
assert report["completed_steps"] <= 500 and report["config"] == {"max_updates": 500, "max_seconds": 900} and report["learning_rate"] == 2e-5, "预算或学习率改变"  # 预先固定。
assert report["balanced_manifest_sha256"] == sha((DIRECTORY / "manifest.json").read_bytes()) and len(manifest["excluded_train"]) == 4, "派生版本错误"  # 验证不移动。
sampler, seen, counts, references = initial_sampler(), {"general": 0, "tasks": 0}, {f: 0 for f in FAMILIES}, []  # 独立重放路线。
lengths = {kind: {r["id"]: sum(t != -100 for t in encode_dialogue(r["messages"], tokenizer)[1]) for r in rows["train"][kind]} for kind in ("general", "tasks")}  # 缓存各行有效目标数。
for _ in range(report["completed_steps"]):  # 仅重放取数，不训练。
    sampler, selected, refs = select_records(sampler, rows, pools)  # 确定性独立池游标。
    assert len(selected) == 8 and all(ref[0] == 0 for ref in refs[:4]) and all(ref[0] > 0 for ref in refs[4:]), "组件比例错误"  # 每步确实4加4。
    references.extend(refs)  # 保存全部成功曝光引用。
    for i, row in enumerate(selected):  # 累计每条真实目标。
        kind = "general" if i < 4 else "tasks"  # 布局固定。
        seen[kind] += lengths[kind][row["id"]]  # 忽略用户标签与填充。
        if i >= 4:  # 十类轮转计数。
            counts[row["family"]] += 1  # 五步内各两条。
assert sampler == report["sampler"] and seen == report["seen_positions"] and counts == report["family_record_counts"] and sha(np.asarray(references, dtype=np.int64).tobytes()) == report["exposure_sha256"], "曝光或游标不一致"  # 不把溢出尝试算正式训练。
assert len(set(counts.values())) == 1 and sum(counts.values()) == report["completed_steps"] * 4, "任务族不均衡"  # 当前500步为五步整数倍。
best, significant_reference, bad = float("inf"), float("inf"), 0  # 重放最佳和早停规则。
for entry in report["history"]:  # 包括初始候选。
    general, tasks = entry["general"], entry["tasks"]  # 分项验证。
    assert general["positions"] == 573 and tasks["positions"] == 1113 and len(tasks["family_record_ce"]) == 10, "验证范围改变"  # 十族必须齐全。
    assert abs(tasks["macro_record_ce"] - sum(tasks["family_record_ce"].values()) / 10) < 1e-9, "任务宏平均错误"  # 不按token量压过短题。
    score = 0.5 * general["token_loss"] + 0.5 * tasks["macro_record_ce"]  # 固定二类权重。
    eligible = general["token_loss"] <= report["baseline"]["general"] and tasks["macro_record_ce"] <= report["baseline"]["tasks"]  # 两项均不劣于起点。
    assert eligible == entry["eligible"] and abs(score - entry["score"]) < 1e-9, "选优规则错误"  # 不按生成结果换标准。
    if eligible and score < best:  # 严格改善即可保存最佳。
        best, best_step = score, entry["step"]  # 与显著改善阈值独立。
    significant = eligible and score < significant_reference - 0.01  # 固定早停阈值。
    if significant:  # 达到阈值才重置等待。
        significant_reference, bad = score, 0  # 独立参考。
    elif entry["step"] > 0:  # 起点不记失败。
        bad += 1  # 累计一次未改善检查。
    assert significant == entry["significant"] and bad == entry["bad_checks"], "早停记录错误"  # 顺序重放。
assert best_step == report["best_step"] and best == report["best_score"] and bad == 2 and report["stop_reason"] == "early_stopping", "最佳或停止错误"  # 本次同时达到500上限，没有节省更新数。
file = ROOT / "model/lesson55/chat_fp16.pt"  # 实际最佳推理文件。
assert sha(file.read_bytes()) == report["artifacts"][file.name]["sha256"] and file.stat().st_size < 1_000_000_000, "推理文件错误"  # 小于1GB实际字节。
state = torch.load(file, map_location="cpu", weights_only=True)  # CPU安全读取。
assert state["format"] == "chat_balanced55_inference_v1" and state["step"] == best_step and state["pretrain_step"] == 3020, "推理来源错误"  # 不是最后500步。
model = ChatLM(**state["model_config"])  # 相同30M结构。
model.load_state_dict(state["model_state"])  # 导出FP16装入FP32。
for kind in ("general", "tasks"):  # 每类四条CPU子集。
    metric = evaluate_component(model, rows["validation"][kind][:4], tokenizer, task=kind == "tasks")  # 仅前向。
    expected = report["export_ci_subset"][kind]  # 相同GPU子集。
    assert metric["positions"] == expected["positions"] and abs(metric["token_loss"] - expected["token_loss"]) < 0.003, "CPU导出复核错误"  # 平台精度容差。
    print("CPU四条：", kind, metric)  # 明确检查范围。
resume = json.loads((ROOT / "docs/training_runs/lesson55_resume.json").read_text(encoding="utf-8"))  # 实际完整恢复证据。
assert resume["formal_checkpoint_step"] == report["completed_steps"] and resume["max_parameter_abs_diff"] <= 1e-6 and resume["optimizer_scaler_sampler_equal"] and resume["formal_checkpoint_sha256_unchanged"] == report["artifacts"]["last_train.pt"]["sha256"], "恢复证据错误"  # 核验副本更新不算正式训练。
assets = json.loads((ROOT / "docs/training_runs/lesson55_assets.json").read_text(encoding="utf-8"))  # 两份完整状态的公开回执。
delivery = json.loads((ROOT / "docs/training_runs/lesson55_delivery.json").read_text(encoding="utf-8"))  # 实际重组及公开下载证据。
assert not assets["draft"] and assets["tag"] == "lesson55-balanced-sft-pilot", "完整状态未公开"  # 草稿不能冒充完成。
for name in ("best_train.pt", "last_train.pt"):  # 第200和500步必须分别保留。
    artifact = assets["files"][name]  # 每份各43片。
    assert artifact["sha256"] == report["artifacts"][name]["sha256"] == delivery["offline_reconstruction"][name]["sha256"] and sum(p["bytes"] for p in artifact["parts"]) == artifact["bytes"], "完整交付摘要错误"  # 与实际重组一致。
    for index, part in enumerate(artifact["parts"], 1):  # 顺序即重组顺序。
        assert part["name"] == f"{name}.part8m{index:03d}" and part["remote_digest"] == "sha256:" + part["sha256"] and "/download/lesson55-balanced-sft-pilot/" in part["url"], "分片编号或远端摘要错误"  # CI不重复下载720MB。
assert delivery["public_probe"]["sha256"] == assets["files"]["best_train.pt"]["parts"][0]["sha256"], "公开下载探针不一致"  # 实际无凭据下载过最佳首片。
print("平衡SFT数据、权重梯度、曝光、分项验证、最佳导出及恢复检查：通过")  # 不宣称聊天通过。
