import json  # 保存实际恢复检查结果。
from train_balanced55 import load_data, select_records, make_batches, update, OUT, DIRECTORY  # 使用正式训练的同一条更新路径。
from chat_model import ChatLM, torch  # 检查真实30M模型。
from bounded_recurrent import cpu_tree  # 将两条分支的状态移到CPU比较。
from check_sft_resume import equal  # 比较优化器和缩放器的全部嵌套状态。
from prepare_chat_corpus import ROOT, sha, dump  # 固定文件摘要。


def branch(path, rows, tokenizer, pools):  # 对独立副本执行相同的下一步。
    state = torch.load(path, map_location="cpu", weights_only=True)  # 完整参数、优化器、随机数与数据进度。
    assert state["format"] == "chat_balanced55_train_v1" and state["balanced_manifest_sha256"] == sha((DIRECTORY / "manifest.json").read_bytes()), "恢复版本错误"  # 游标不能套到其他语料。
    model = ChatLM(**state["model_config"]).cuda()  # 独立核验模型。
    model.load_state_dict(state["model_state"])  # 恢复FP32主参数。
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)  # 随后恢复保存的参数组。
    optimizer.load_state_dict(state["optimizer_state"])  # 保留m、v与累计t。
    scaler = torch.amp.GradScaler("cuda")  # 初始化后恢复动态缩放历史。
    scaler.load_state_dict(state["scaler_state"])  # 不是只恢复一个比例数字。
    torch.set_rng_state(state["torch_rng_state"])  # CPU随机状态。
    torch.cuda.set_rng_state_all(state["cuda_rng_states"])  # CUDA随机状态。
    pending, selected, references = select_records(state["sampler"], rows, pools)  # 恢复十一个池及任务轮转位置。
    success, components, norm = update(model, optimizer, scaler, make_batches(selected, tokenizer))  # 四次backward，一次真实step。
    assert success, "核验更新溢出"  # 不把跳过当作下一步一致。
    return cpu_tree(model.state_dict()), cpu_tree(optimizer.state_dict()), scaler.state_dict(), pending, references  # 只修改副本。


def main():  # 不追加正式训练。
    torch.set_num_threads(4)  # 与训练线程数相同。
    torch.backends.cuda.matmul.allow_tf32 = False  # 保持数值路径一致。
    rows, tokenizer, manifest, pools = load_data()  # 冻结语料完整检查。
    path, temporary = OUT / "last_train.pt", OUT / "resume_verification_copy.pt"  # 临时文件仅放本课目录。
    before = sha(path.read_bytes())  # 正式文件不得被核验覆盖。
    saved = torch.load(path, map_location="cpu", weights_only=True)  # 末次正式状态。
    assert {int(v["step"].item()) for v in saved["optimizer_state"]["state"].values()} == {saved["step"]}, "AdamW计数错误"  # SFT阶段从零计数。
    assert not temporary.exists(), "临时文件已存在"  # 不覆盖未知文件。
    try:  # 临时保存后实际加载，不仅比较内存副本。
        torch.save(saved, temporary)  # 保留完整状态。
        first = branch(path, rows, tokenizer, pools)  # 直接恢复分支。
        torch.cuda.empty_cache()  # 减少连续两分支的显存峰值。
        second = branch(temporary, rows, tokenizer, pools)  # 保存重载分支。
    finally:  # 只清理本次明确创建的单文件。
        temporary.unlink(missing_ok=True)  # 不递归删除目录。
    error = max(float((first[0][k] - second[0][k]).abs().max().item()) for k in first[0])  # 全模型逐元素检查。
    same = all(equal(first[i], second[i]) for i in range(1, 5))  # AdamW、Scaler、游标与实际下批记录全部一致。
    assert error <= 1e-6 and same and sha(path.read_bytes()) == before, "完整平衡SFT恢复不一致"  # 两次核验更新不算正式新增。
    result = {"formal_checkpoint_step": saved["step"], "verification_copy_updates": 2, "max_parameter_abs_diff": error, "optimizer_scaler_sampler_equal": same, "formal_checkpoint_sha256_unchanged": before}  # 明确区分计数。
    (ROOT / "docs/training_runs/lesson55_resume.json").write_bytes(dump(result))  # 独立证据文件。
    print(json.dumps(result, ensure_ascii=False, indent=2))  # 仅输出检查结果。


if __name__ == "__main__":  # 导入不会执行更新。
    main()  # 显式运行才做两次副本核验。
