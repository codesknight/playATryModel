import json  # 读取已完成对照，不重新训练。
import sys  # 导入本课正式采样和验证。
from pathlib import Path  # 项目根目录。
import numpy as np  # 重建实际曝光指纹。
ROOT = Path(__file__).resolve().parents[2]  # 不依赖执行目录。
sys.path.insert(0, str(ROOT / "scripts/experiments"))  # 导入不会启动训练。
from train_stratified57 import load_data, freeze_plan, initial_sampler, select_records, selection, evaluate_component, BRANCHES, CARDS, FACTS, MEMORY  # 同一方案与实现。
from sft_batches import encode_dialogue  # 有效目标的真实数量。
from chat_model import ChatLM, torch  # CPU复算推理小子集。
from prepare_chat_corpus import sha  # 文件和引用摘要。
torch.set_num_threads(2)  # CI不使用CUDA。
rows, tokenizer, manifest, pools = load_data()  # 数据和三个留出范围先核验。
spec = freeze_plan(manifest)  # 方案不能因结果而改写。
report = json.loads((ROOT / "docs/training_runs/lesson57.json").read_text(encoding="utf-8"))  # 实际两分支记录。
analysis = json.loads((ROOT / "docs/training_runs/lesson57_analysis.json").read_text(encoding="utf-8"))  # 时间超目标和开发样例边界必须公开记录。
assert analysis["source_report_sha256"] == sha((ROOT / "docs/training_runs/lesson57.json").read_bytes()) and abs(analysis["budget"]["actual_time_over_target_seconds"] - max(0, report["experiment_seconds"] - 900)) < 1e-9, "实际时间超目标未如实记录"  # 不能将软更新门槛冒充硬墙钟上限。
source = json.loads((ROOT / "docs/training_runs/lesson54.json").read_text(encoding="utf-8"))  # 固定3020步来源。
assert report["source_sha256"] == source["artifacts"]["best_train.pt"]["sha256"] and report["pretrain_step"] == 3020 and report["spec"] == spec, "基础或方案错误"  # 两分支不能使用不同起点。
assert report["completed_steps"] == sum(b["completed_steps"] for b in report["branches"].values()) <= 1000 and not spec["early_stopping"], "总预算错误"  # 总数不是单个模型步数。
lengths = {kind: [sum(y != -100 for y in encode_dialogue(r["messages"], tokenizer)[1]) for r in rows[kind]] for kind in ("general", "tasks")}  # 记录长度不同，不能盲乘固定常数。
replayed_tasks = {}  # 两分支共同任务前缀应一致。
for branch in BRANCHES:  # 两个完整训练轨迹分别核对。
    result = report["branches"][branch]  # 独立阶段计数。
    assert 0 < result["completed_steps"] <= 500 and result["stop_reason"] in ("updates", "time"), "分支预算错误"  # 不因结果差自动加步。
    sampler, refs, counts, seen, task_refs = initial_sampler(), [], {}, {"general": 0, "tasks": 0}, []  # 从零重放。
    for _ in range(result["completed_steps"]):  # 只取数，不更新模型。
        sampler, selected, references = select_records(sampler, branch, rows, pools)  # 20个池及两指针。
        refs.extend(references)  # 全部成功曝光。
        task_refs.extend(references[4:])  # 保留独立任务流。
        for i, (row, reference) in enumerate(zip(selected, references)):  # 分别累计有效目标与类别。
            kind = "general" if i < 4 else "tasks"  # 原损失布局不变。
            seen[kind] += lengths[kind][reference[2]]  # 真实组件内行号。
            counts[row["family"]] = counts.get(row["family"], 0) + 1  # 各类别曝光。
    assert sampler == result["sampler"] and seen == result["seen_positions"] and counts == result["family_record_counts"] and sha(np.asarray(refs, dtype=np.int64).tobytes()) == result["exposure_sha256"], "曝光或恢复游标错误"  # 重试不重复计数。
    assert sha(np.asarray(task_refs, dtype=np.int64).tobytes()) == result["task_exposure_sha256"], "任务曝光摘要错误"  # 两分支任务流独立可核验。
    replayed_tasks[branch] = task_refs  # 稍后比较共同成功更新前缀。
    if branch == "stratified":  # B固定四槽的数量约束。
        assert counts["inherited_general"] == result["completed_steps"] and max(counts[f] for f in CARDS) - min(counts[f] for f in CARDS) <= 1, "语言卡轮转错误"  # 每更新一条卡，四类交替。
        assert all(abs(counts[pair[0]] - counts[pair[1]]) <= 1 for pair in (FACTS, MEMORY)), "资料或记忆交替错误"  # 两族均衡。
    best, step = float("inf"), None  # 独立重放选优。
    for entry in result["history"]:  # 所有检查点含起点。
        values = entry["metrics"]  # 三范围各自统计。
        assert values["old_general"]["positions"] == 573 and values["new_general"]["positions"] == 1204 and values["tasks"]["positions"] == 1113, "验证范围改变"  # 不挑容易题。
        assert len(values["new_general"]["family_record_ce"]) == 8 and len(values["tasks"]["family_record_ce"]) == 10, "类别验证缺失"  # 新一般和数值任务不可混为一个宏指标。
        score, eligible, components = selection(values, result["baseline"])  # 固定.25/.25/.5。
        assert abs(score - entry["score"]) < 1e-9 and eligible == entry["eligible"], "选优规则错误"  # 所有分支同标准。
        if eligible and score < best:  # 起点也是候选。
            best, step = score, entry["step"]  # 不按真实回答主观换权重。
    assert best == result["best_score"] and step == result["best_step"], "分支最佳错误"  # 最后不是默认最佳。
    file = ROOT / f"model/lesson57/{branch}_fp16.pt"  # 两个推理分支都交付。
    assert sha(file.read_bytes()) == report["artifacts"][file.name]["sha256"] and file.stat().st_size < 1_000_000_000, "推理文件错误或超预算"  # 文件实际小于1GB。
    saved = torch.load(file, map_location="cpu", weights_only=True)  # 不依赖GPU。
    assert saved["branch"] == branch and saved["step"] == step and saved["format"] == "chat_stratified57_inference_v1", "推理来源错误"  # 不拿另一个分支替代。
    model = ChatLM(**saved["model_config"])  # 相同30M结构。
    model.load_state_dict(saved["model_state"])  # FP16舍入后的实际权重。
    for kind, key in (("old_general", "old_validation"), ("new_general", "new_validation"), ("tasks", "task_validation")):  # 每范围四会话，非全量CPU验证。
        metric = evaluate_component(model, rows[key][:4], tokenizer, task=kind != "old_general")  # 只前向。
        expected = result["export_ci_subset"][kind]  # 相同GPU范围。
        assert metric["positions"] == expected["positions"] and abs(metric["token_loss"] - expected["token_loss"]) < 0.003, "CPU导出复核错误"  # 平台浮点容差。
        print("CPU四会话：", branch, kind, metric["token_loss"])  # 明确范围。
common = min(len(v) for v in replayed_tasks.values())  # 时间预算不同也只能比较共同前缀。
assert replayed_tasks["uniform"][:common] == replayed_tasks["stratified"][:common], "对照任务流不同"  # 改变因素限定为一般采样。
winner = min(BRANCHES, key=lambda b: report["branches"][b]["best_score"])  # 预设三项分数选全局候选。
assert winner == report["best_branch"] and report["best_step"] == report["branches"][winner]["best_step"], "选中分支错误"  # 不保证B必胜。
assert sha((ROOT / "model/lesson57/chat_fp16.pt").read_bytes()) == report["artifacts"][winner + "_fp16.pt"]["sha256"], "默认本课文件不对应选中分支"  # 与真实交付一致。
for name in BRANCHES:  # 两分支起点相同。
    assert max(abs(a - b) for a, b in zip(report["branches"][name]["baseline"], report["branches"]["uniform"]["baseline"])) < 1e-5, "基础验证未复现"  # 不能拿不同起点比较。
resume = json.loads((ROOT / "docs/training_runs/lesson57_resume.json").read_text(encoding="utf-8"))  # 两分支完整恢复证据。
for branch in BRANCHES:  # 两个副本路径均验证。
    proof = resume["branches"][branch]  # 保存再加载同一下一步。
    assert proof["formal_checkpoint_step"] == report["branches"][branch]["completed_steps"] and proof["max_parameter_abs_diff"] <= 1e-6 and proof["optimizer_scaler_sampler_equal"] and proof["formal_checkpoint_sha256_unchanged"] == report["artifacts"][branch + "_last_train.pt"]["sha256"], "完整恢复错误"  # 四次副本更新不算正式1000次。
assets = json.loads((ROOT / "docs/training_runs/lesson57_assets.json").read_text(encoding="utf-8"))  # 两分支完整状态的公开回执。
delivery = json.loads((ROOT / "docs/training_runs/lesson57_delivery.json").read_text(encoding="utf-8"))  # 实际离线重组和公开下载证据。
assert not assets["draft"] and assets["tag"] == "lesson57-sampling-comparison" and assets["default_checkpoint"] == winner + "_best_train.pt", "完整交付尚未公开或默认分支错误"  # 不把草稿当交付完成。
for branch in BRANCHES:  # 四份完整状态都须能重组。
    for suffix in ("last", "best"):  # 各分支分别保留最佳与最近。
        name = f"{branch}_{suffix}_train.pt"  # 明确完整文件身份。
        artifact = assets["files"][name]  # 同内容可以使用显式别名。
        canonical = artifact.get("same_as", name)  # 只有摘要相同才能复用分片。
        assert artifact["sha256"] == report["artifacts"][name]["sha256"] == delivery["offline_reconstruction"][name]["sha256"] == assets["files"][canonical]["sha256"] and sum(p["bytes"] for p in artifact["parts"]) == artifact["bytes"], "完整状态重组或别名错误"  # 不混用不同阶段权重。
        for index, part in enumerate(artifact["parts"], 1):  # 按编号顺序重组。
            assert part["name"] == f"{canonical}.part8m{index:03d}" and part["remote_digest"] == "sha256:" + part["sha256"] and "/download/lesson57-sampling-comparison/" in part["url"], "分片顺序或远端摘要错误"  # CI不重复下载约1.44GB。
assert delivery["public_probe"]["sha256"] == assets["files"][assets["default_checkpoint"]]["parts"][0]["sha256"], "公开下载探针失败"  # 实际无凭据下载过选中分支首片。
assert delivery["selected_file_reconstruction"]["sha256"] == assets["files"][assets["default_checkpoint"]]["sha256"], "选中完整文件实际重组失败"  # 不仅核验单片。
print("两分支同源同任务流、分类轮转、三范围验证、最佳导出和完整恢复检查：通过")  # 不是聊天能力验收。
