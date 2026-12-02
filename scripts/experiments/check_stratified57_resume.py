import json  # 保存两分支恢复核验结果。
from train_stratified57 import load_data, select_records, make_batches, update, OUT, DIRECTORY, BRANCHES  # 同一正式采样和更新路径。
from chat_model import ChatLM, torch  # 检查真实30M模型。
from bounded_recurrent import cpu_tree  # 完整参数与优化器移到CPU比较。
from check_sft_resume import equal  # 递归比较张量与嵌套状态。
from prepare_chat_corpus import ROOT, sha, dump  # 固定文件摘要。


def next_step(path, rows, tokenizer, pools):  # 独立副本执行保存位置之后的一步。
    saved = torch.load(path, map_location="cpu", weights_only=True)  # 完整FP32状态，不是推理文件。
    assert saved["format"] == "chat_stratified57_train_v1" and saved["experiment_sha256"] == sha((DIRECTORY / "experiment.json").read_bytes()), "恢复方案错误"  # 分类轮转不能套用另一版本。
    assert saved["data_sha256"] == sha((ROOT / "data/chat56/manifest.json").read_bytes()), "恢复数据版本错误"  # 必须是同一记录顺序。
    model = ChatLM(**saved["model_config"]).cuda()  # 独立核验分支。
    model.load_state_dict(saved["model_state"])  # 恢复FP32主参数。
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)  # 随后恢复实际参数组。
    optimizer.load_state_dict(saved["optimizer_state"])  # 保留m、v与t。
    scaler = torch.amp.GradScaler("cuda")  # 动态缩放从保存历史恢复。
    scaler.load_state_dict(saved["scaler_state"])  # 不是只设置初始比例。
    torch.set_rng_state(saved["torch_rng_state"])  # CPU随机状态。
    torch.cuda.set_rng_state_all(saved["cuda_rng_states"])  # CUDA随机状态。
    pending, selected, refs = select_records(saved["sampler"], saved["branch"], rows, pools)  # 包括分类轮转及任务族指针。
    success, components, norm = update(model, optimizer, scaler, make_batches(selected, tokenizer))  # 相同下一组四微批。
    assert success, "核验更新发生溢出"  # 跳过不能冒充恢复一致。
    return cpu_tree(model.state_dict()), cpu_tree(optimizer.state_dict()), scaler.state_dict(), pending, refs  # 不覆盖正式文件。


def main():  # 两分支各做直接恢复与保存重载两条核验路径。
    torch.set_num_threads(4)  # 与正式训练一致。
    torch.backends.cuda.matmul.allow_tf32 = False  # 保持数值设置。
    rows, tokenizer, manifest, pools = load_data()  # 数据完整性检查。
    results = {}  # 每个分支独立证据。
    for branch in BRANCHES:  # 不是只核验获胜分支。
        path, temporary = OUT / f"{branch}_last_train.pt", OUT / f"{branch}_verification_copy.pt"  # 明确的临时单文件。
        before = sha(path.read_bytes())  # 正式状态必须保持。
        saved = torch.load(path, map_location="cpu", weights_only=True)  # 最近真实更新位置。
        assert {int(v["step"].item()) for v in saved["optimizer_state"]["state"].values()} == {saved["step"]}, "优化器累计步数错误"  # 不把两分支步数相加到单个模型。
        assert not temporary.exists(), "临时文件已经存在"  # 不覆盖未知内容。
        try:  # 真实保存和加载，不只是浅复制内存。
            torch.save(saved, temporary)  # 序列化全部历史。
            first = next_step(path, rows, tokenizer, pools)  # 直接恢复路径。
            torch.cuda.empty_cache()  # 减少显存峰值。
            second = next_step(temporary, rows, tokenizer, pools)  # 保存重载路径。
        finally:  # 只删除自己本次明确创建的文件。
            temporary.unlink(missing_ok=True)  # 不递归操作目录。
        error = max(float((first[0][k] - second[0][k]).abs().max().item()) for k in first[0])  # 全模型逐元素比较。
        same = all(equal(first[i], second[i]) for i in range(1, 5))  # 优化器、Scaler、池游标和下批引用。
        assert error <= 1e-6 and same and sha(path.read_bytes()) == before, "完整分类采样恢复不一致"  # 不修改正式训练计数。
        results[branch] = {"formal_checkpoint_step": saved["step"], "max_parameter_abs_diff": error, "optimizer_scaler_sampler_equal": same, "formal_checkpoint_sha256_unchanged": before}  # 副本更新另计。
    result = {"branches": results, "verification_copy_updates": 4}  # 四次检查更新不属于正式1000次。
    (ROOT / "docs/training_runs/lesson57_resume.json").write_bytes(dump(result))  # 独立恢复证据。
    print(json.dumps(result, ensure_ascii=False, indent=2))  # 只打印结果。


if __name__ == "__main__":  # 导入不会更新任何模型。
    main()  # 显式运行才进行副本核验。
