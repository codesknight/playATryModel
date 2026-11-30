import argparse  # 更新与时间预算在看到结果前固定。
import json  # 保存两类验证、原始生成及完整恢复状态。
import shutil  # 最佳与最后相同时保留相同文件字节。
from time import perf_counter  # 在累积组边界检查时间。
import numpy as np  # 确定性逐池打乱记录。
from chat_model import ChatLM, torch, F, nn  # 与3020步基础模型相同的30M结构。
from train_chat_sft import tensors, development, reply  # 复用BPE批次和真实生成历史。
from prepare_balanced55 import DIRECTORY, FAMILIES  # 原文件不改，使用训练侧去等价题后的派生版本。
from prepare_chat54 import verify_task  # 自由生成结果只作严格格式及答案检查。
from sft_batches import ROOT, load_tokenizer  # 分词器保持6400词。
from prepare_chat_corpus import sha, dump  # 固定字节和文件摘要。
from bounded_recurrent import cpu_tree  # 完整保存FP32主参数及AdamW历史。
OUT = ROOT / "model/lesson55"  # 不覆盖原基础或SFT模型。
POOL_NAMES = ("general",) + FAMILIES  # 每个池保留独立轮号和下一行偏移。
SYSTEM = "你是一个中文助手，请准确、简洁地回答问题。"  # 与原课程一致。


def load_data():  # 所有输入和审核出处都冻结后才启动训练。
    path = DIRECTORY / "manifest.json"  # 派生版本保留父来源与排除记录。
    manifest = json.loads(path.read_text(encoding="utf-8"))  # 不重新划分验证题。
    rows = {split: {} for split in ("train", "validation")}  # 两个组件分别保存。
    for kind in ("general", "tasks"):  # 不统一拼成一个大随机列表。
        for split in ("train", "validation"):  # 未打开测试正文。
            file = DIRECTORY / f"{kind}_{split}.jsonl"  # 四个明确文件。
            assert sha(file.read_bytes()) == manifest["files"][file.name], "SFT文件版本改变"  # 不沿用过期审核决定。
            rows[split][kind] = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]  # 完整消息不裁断。
    train_keys = {r["equivalence_group"] for component in rows["train"].values() for r in component}  # 两类训练共同检查。
    validation_keys = {r["equivalence_group"] for component in rows["validation"].values() for r in component}  # 所有验证键受保护。
    assert not train_keys & validation_keys, "跨组件等价组泄漏"  # 检查比精确首问更强，但仍非完整语义去重。
    tokenizer = load_tokenizer()  # 模型编号不改变。
    assert manifest["tokenizer_sha256"] == sha((ROOT / "data/chat48/tokenizer/tokenizer.json").read_bytes()), "词表改变"  # 相同词表大小不能换规则。
    pools = {"general": list(range(len(rows["train"]["general"])))}  # 一般会话按记录逐轮打乱。
    for family in FAMILIES:  # 任务族各有独立池。
        pools[family] = [i for i, row in enumerate(rows["train"]["tasks"]) if row["family"] == family]  # 小族不会被大族按行数淹没。
        assert pools[family], "任务族没有训练记录"  # 空池不可能作均衡采样。
    return rows, tokenizer, manifest, pools  # 训练及复核用同一实现。


def initial_sampler():  # 新SFT目标的独立数据进度。
    return {"pools": {name: {"epoch": 0, "offset": 0} for name in POOL_NAMES}, "family_turn": 0}  # 不继承基础预训练的三个域游标。


def select_records(sampler, rows, pools):  # 纯采样，调用者成功更新后才提交新状态。
    pending = {"pools": {name: dict(cursor) for name, cursor in sampler["pools"].items()}, "family_turn": sampler["family_turn"]}  # 不原地改正式游标。
    records, references = [], []  # 顺序固定为4一般、4任务。
    for position in range(8):  # 一组八条完整会话。
        if position < 4:  # 前四条来自一般问答。
            pool, kind = "general", "general"  # 原多轮变体仍是一般组件。
        else:  # 后四条按任务族轮转。
            pool, kind = FAMILIES[pending["family_turn"] % 10], "tasks"  # 五个更新正好每族两条。
            pending["family_turn"] += 1  # 仅暂存族轮转位置。
        code, cursor = POOL_NAMES.index(pool), pending["pools"][pool]  # 固定池编号用于指纹。
        order = np.random.default_rng(1550 + code * 1000 + cursor["epoch"]).permutation(len(pools[pool]))  # 每池每轮独立确定性打乱。
        index = pools[pool][int(order[cursor["offset"]])]  # 真实组件内行号。
        records.append(rows["train"][kind][index])  # 不把标签或验证输入作为训练行。
        references.append((code, cursor["epoch"], index))  # 指纹包含池、轮号和真实行号。
        cursor["offset"] += 1  # 推进暂存池位置。
        if cursor["offset"] == len(pools[pool]):  # 当前池用完才换轮。
            pending["pools"][pool] = {"epoch": cursor["epoch"] + 1, "offset": 0}  # 不重置网络或优化器。
    return pending, records, references  # 溢出重试不重复提交采样。


def make_batches(records, tokenizer, device="cuda"):  # 四个微批，每批两条完整会话。
    return [tensors(records[i:i + 2], tokenizer, device) for i in range(0, 8, 2)]  # 保留右填PAD及-100标签。


def weighted_terms(logits, y, general_positions, is_general):  # 明确区分全位置等权与组件/任务族等权。
    per_position = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none").view_as(y)  # 忽略标签的直接损失为0。
    if is_general:  # 一般问答仍以本组全部一般目标数归一。
        raw = per_position.sum() / general_positions  # 两个一般微批的贡献可直接相加。
        return 0.5 * raw, raw  # 全部一般组件总权重0.5。
    counts = (y != -100).sum(dim=1)  # 每道任务的有效回答长度不同。
    raw = (per_position.sum(dim=1) / counts).sum() / 4  # 四道任务各自求均值后等权，避免长数组题压过短整数题。
    return 0.5 * raw, raw  # 任务组件总权重0.5；任务族通过轮转等频。


def update(model, optimizer, scaler, batches):  # 一组真实更新，独立于游标提交。
    model.train()  # 验证后回到训练模式。
    optimizer.zero_grad(set_to_none=True)  # 仅在累积组开始清梯度。
    general_positions = sum(int((y != -100).sum().item()) for _, y in batches[:2])  # 四条一般问答共享分母。
    components = {"general": 0.0, "tasks": 0.0}  # 两项原始损失分开记录。
    for i, (x, y) in enumerate(batches):  # 前两微批一般问答，后两微批任务。
        with torch.autocast("cuda", dtype=torch.float16):  # FP32主参数配合FP16计算。
            loss, raw = weighted_terms(model(x), y, general_positions, i < 2)  # 不再声称这是所有token等权的目标。
        components["general" if i < 2 else "tasks"] += float(raw.item())  # 两项相加后再分别乘0.5。
        scaler.scale(loss).backward()  # 累积四次反向传播但暂不step。
    scaler.unscale_(optimizer)  # 裁剪前还原真实梯度。
    norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())  # 全组统一裁剪。
    previous = scaler.get_scale()  # 区分真实成功与溢出跳过。
    scaler.step(optimizer)  # 一组至多一次更新。
    scaler.update()  # 维护动态缩放历史。
    return scaler.get_scale() >= previous, components, norm  # 失败时调用者重试同一批。


@torch.no_grad()  # 验证不更新参数。
def evaluate_component(model, rows, tokenizer, task=False):  # 两类都显示token指标，任务另显示族宏平均。
    model.eval()  # 当前结构无dropout，仍明确切换。
    device = next(model.parameters()).device  # 支持CPU导出验收。
    total, positions, correct, families = 0.0, 0, 0, {}  # 累计而非平均微批均值。
    for start in range(0, len(rows), 4):  # 小批次避免大logits占内存。
        selected = rows[start:start + 4]  # 最后一批可不足四条。
        x, y = tensors(selected, tokenizer, device)  # 模板与训练相同。
        logits = model(x).float()  # 固定FP32验证前向口径。
        per = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none").view_as(y)  # 有效位置逐位损失。
        counts = (y != -100).sum(dim=1)  # 每条真实回答目标数。
        total += float(per.sum().item())  # token均值仍以总目标数为分母。
        positions += int(counts.sum().item())  # 用户和填充不计入。
        correct += int(((logits.argmax(-1) == y) & (y != -100)).sum().item())  # 不是自由生成整题正确率。
        if task:  # 每类以记录均值累计，再让十类等权。
            for row, loss in zip(selected, per.sum(dim=1) / counts):  # 长短任务先各自归一。
                values = families.setdefault(row["family"], [])  # 所有家庭样例均保留。
                values.append(float(loss.item()))  # 不把长数组的token数当族权重。
    result = {"token_loss": total / positions, "positions": positions, "correct": correct, "token_accuracy": correct / positions}  # 总token指标可与父版本范围比较。
    if task:  # 选优用的任务宏平均明确记录。
        result["family_record_ce"] = {name: sum(values) / len(values) for name, values in families.items()}  # 每族内部记录等权。
        result["macro_record_ce"] = sum(result["family_record_ce"].values()) / len(families)  # 十族等权，而非混合token均值。
    return result  # 不隐藏任何组件。


def development_tasks(model, rows, tokenizer):  # 固定每族一条自由生成开发题，不用于选优。
    selected = [min((r for r in rows if r["family"] == family), key=lambda r: r["id"]) for family in FAMILIES]  # 运行前固定顺序及题号。
    output = []  # 对错和格式失败全部保存。
    for row in selected:  # 不向生成器传入标准助手答案。
        generated = reply(model, tokenizer, row["messages"][:-1], max_new=32)  # 使用真实问题生成正文。
        proposed = {**row, "messages": row["messages"][:-1] + [{"role": "assistant", "content": generated["text"]}]}  # 严格检查实际生成文本。
        try:  # 不删除代码围栏、单位或多余解释来美化结果。
            verify_task(proposed)  # 提示要求整数或JSON，直接按规范判断。
            passed = True  # 正确内容与格式均通过。
        except (AssertionError, ValueError, TypeError, KeyError):  # 所有不合格格式或错误答案都记失败。
            passed = False  # 不把解析失败样例跳过。
        output.append({"id": row["id"], "family": row["family"], "prompt": row["messages"][-2]["content"], "expected": row["messages"][-1]["content"], **generated, "passed": passed})  # 仅十个开发样例，不冒充全验证精确率。
    return output  # 同一题集用于每个检查点。


def main():  # 新3020步基础参数上的平衡SFT阶段。
    parser = argparse.ArgumentParser()  # 阶段预算在起点前固定。
    parser.add_argument("--max-updates", type=int, default=500)  # 最多成功更新500次。
    parser.add_argument("--max-seconds", type=float, default=900)  # 累积组边界截止15分钟。
    args = parser.parse_args()  # 写入报告的实际配置。
    assert 0 < args.max_updates <= 500 and 0 < args.max_seconds <= 900, "超过本阶段预算"  # 不因表现不足自动延长。
    assert torch.cuda.is_available(), "正式阶段需要CUDA环境"  # 不意外在CPU长训练。
    torch.set_num_threads(4)  # 限制CPU线程。
    torch.manual_seed(1555)  # 固定构造与本阶段随机状态。
    torch.backends.cuda.matmul.allow_tf32 = False  # 与原评估精度一致。
    rows, tokenizer, manifest, pools = load_data()  # 隔离检查先于任何更新。
    source = ROOT / "model/lesson54/best_train.pt"  # 不使用旧SFT过拟合状态。
    previous = json.loads((ROOT / "docs/training_runs/lesson54.json").read_text(encoding="utf-8"))  # 第3020步来源证据。
    source_hash = sha(source.read_bytes())  # 完整FP32来源，不是FP16导出。
    assert source_hash == previous["artifacts"][source.name]["sha256"], "基础来源错误"  # 不能偷偷换起点。
    saved = torch.load(source, map_location="cpu", weights_only=True)  # 只继承模型参数，新目标重建优化器。
    assert saved["step"] == 3020, "不是新3020步基础检查点"  # 旧2020步分支保持独立。
    model = ChatLM(**saved["model_config"]).cuda()  # 同一30M结构。
    model.load_state_dict(saved["model_state"])  # 载入真实FP32主参数。
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)  # 新SFT阶段明确重置历史。
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)  # 动态缩放从本阶段开始。
    OUT.mkdir(exist_ok=True)  # 旧基础和旧SFT文件均不覆盖。
    sampler, step, skipped = initial_sampler(), 0, 0  # 本阶段累计成功更新。
    seen, family_counts, references, history, training = {"general": 0, "tasks": 0}, CounterLike(), [], [], []  # 成功曝光与真实目标数分别记录。
    best_score, best_step, significant_reference, bad_checks = float("inf"), 0, float("inf"), 0  # 最佳与早停参考分开。
    baseline = None  # 第一次验证后固定两项不回退门槛。
    start = perf_counter()  # 阶段计时含起点验证、生成与周期保存。
    def checkpoint():  # 所有候选在同一验证范围上比较。
        nonlocal best_score, best_step, significant_reference, bad_checks, baseline  # 明确管理选优与早停状态。
        general = evaluate_component(model, rows["validation"]["general"], tokenizer)  # 原26条一般验证完整保留。
        tasks = evaluate_component(model, rows["validation"]["tasks"], tokenizer, task=True)  # 原161条任务验证完整保留。
        score = 0.5 * general["token_loss"] + 0.5 * tasks["macro_record_ce"]  # 两类选优权重固定。
        if baseline is None:  # 起点也要保存为可回退候选。
            baseline = {"general": general["token_loss"], "tasks": tasks["macro_record_ce"]}  # 不按后续结果放宽门槛。
        eligible = general["token_loss"] <= baseline["general"] and tasks["macro_record_ce"] <= baseline["tasks"]  # 两项均不劣于起点才允许选优。
        improved = eligible and score < best_score  # 不用某类显著改善抵消另一类超过起点的退化。
        significant = eligible and score < significant_reference - 0.01  # 早停显著改善阈值预先固定。
        if improved:  # 任意严格改善可成为最佳，独立于早停阈值。
            best_score, best_step = score, step  # 当前检查点累计SFT步数。
        if significant:  # 相对上次显著参考降低足够多。
            significant_reference, bad_checks = score, 0  # 清空等待次数。
        elif step > 0:  # 起点不记作失败检查。
            bad_checks += 1  # 未达到显著改善累计一次。
        raw_general = development(model, tokenizer)  # 五个真实回答，包括多轮历史。
        raw_tasks = development_tasks(model, rows["validation"]["tasks"], tokenizer)  # 每族一条自由生成，绝不喂标准答案。
        entry = {"step": step, "general": general, "tasks": tasks, "score": score, "eligible": eligible, "significant": significant, "bad_checks": bad_checks, "general_samples": raw_general, "task_samples": raw_tasks, "elapsed_seconds": perf_counter() - start}  # 原始失败均记录。
        history.append(entry)  # 不只保存最好看的检查点。
        state = {"format": "chat_balanced55_train_v1", "model_config": model.spec, "model_state": cpu_tree(model.state_dict()), "optimizer_state": cpu_tree(optimizer.state_dict()), "scaler_state": scaler.state_dict(), "step": step, "pretrain_step": 3020, "sampler": sampler, "seen_positions": dict(seen), "family_record_counts": dict(family_counts), "data_seed": 1550, "microbatch": 2, "accumulation": 4, "tokenizer_sha256": manifest["tokenizer_sha256"], "balanced_manifest_sha256": sha((DIRECTORY / "manifest.json").read_bytes()), "parent_checkpoint_sha256": source_hash, "torch_rng_state": torch.get_rng_state(), "cuda_rng_states": torch.cuda.get_rng_state_all(), "best_score": best_score, "best_step": best_step, "baseline": baseline, "significant_reference": significant_reference, "bad_checks": bad_checks}  # 所有独立池游标及早停状态保存。
        torch.save(state, OUT / "last_train.pt")  # 最近真实进度。
        if improved:  # 起点或真正合格的新最佳。
            shutil.copyfile(OUT / "last_train.pt", OUT / "best_train.pt")  # 最后即最佳时文件摘要相同。
        print(f"balanced SFT step={step} general={general['token_loss']:.6f} task_macro={tasks['macro_record_ce']:.6f} score={score:.6f} eligible={eligible} best={best_step} bad={bad_checks} task_dev={sum(x['passed'] for x in raw_tasks)}/10", flush=True)  # 开发子集不是通用准确率。
        for case in raw_general:  # 所有一般问题及追问都输出。
            for turn in case:  # 包括错误与空回答。
                print(repr(turn["prompt"]), "=>", repr(turn["text"]), turn["stop_reason"], flush=True)  # 不手工润色。
        return bad_checks >= 2  # 连续两次预设检查无显著改善则早停。
    checkpoint()  # 第一次更新前测新基础模型的同模板起点。
    stopped = False  # 区分早停、步数与时间上限。
    while step < args.max_updates and perf_counter() - start < args.max_seconds:  # 预算后不启动下一组。
        pending, selected, refs = select_records(sampler, rows, pools)  # 4一般+4任务，游标暂不提交。
        batches = make_batches(selected, tokenizer)  # 完整八条会话分成四微批。
        for attempt in range(3):  # 溢出重试同一批和相同族顺序。
            success, components, norm = update(model, optimizer, scaler, batches)  # 新目标权重明确。
            if success:  # 成功才推进数据。
                break  # 不重复已经更新的批次。
            skipped += 1  # 溢出不计成功step。
        else:  # 不无限重试。
            raise RuntimeError("同一平衡SFT组连续三次溢出")  # 保留之前检查点。
        step, sampler = step + 1, pending  # 提交新的全部池位置。
        references.extend(refs)  # 精确记录真实成功曝光。
        seen["general"] += sum(int((y != -100).sum().item()) for _, y in batches[:2])  # 真实一般回答目标数。
        seen["tasks"] += sum(int((y != -100).sum().item()) for _, y in batches[2:])  # 任务目标数不等于一般目标数。
        for row in selected[4:]:  # 独立记录任务族样本数。
            family_counts[row["family"]] += 1  # 五次更新每族恰好两条。
        training.append({"step": step, **components, "weighted_loss": 0.5 * (components["general"] + components["tasks"]), "gradient_norm": norm})  # 不伪装成全token池化损失。
        if step % 25 == 0:  # 定期报告实际进度。
            print(f"balanced train {step}/{args.max_updates} general={components['general']:.6f} tasks={components['tasks']:.6f}", flush=True)  # 两类损失分开。
        if step in (50, 100, 200, 350, args.max_updates):  # 起点前固定检查时间表。
            if checkpoint():  # 达到早停条件立即结束后续更新。
                stopped = True  # 不强行为凑500步继续过拟合。
                break  # 留下最佳与最后两个状态。
    if history[-1]["step"] != step:  # 时间上限可能在检查点之间。
        checkpoint()  # 必要收尾可完成，不再启动更新。
    seconds = perf_counter() - start  # 导出复核另计。
    best = torch.load(OUT / "best_train.pt", map_location="cpu", weights_only=True)  # 不默认使用最后一步。
    model.load_state_dict(best["model_state"])  # 真正的合格最佳候选。
    state = {"format": "chat_balanced55_inference_v1", "model_config": model.spec, "model_state": {name: value.half() for name, value in best["model_state"].items()}, "step": best_step, "pretrain_step": 3020, "tokenizer_sha256": manifest["tokenizer_sha256"], "balanced_manifest_sha256": best["balanced_manifest_sha256"], "system": SYSTEM, "stage": "balanced_sft_pilot_not_chat_acceptance"}  # 推理文件不含优化器。
    torch.save(state, OUT / "chat_fp16.pt")  # 实际文件仍约60MB。
    model.load_state_dict(state["model_state"])  # 对实际FP16舍入后的导出做复算。
    exported = {kind: evaluate_component(model, rows["validation"][kind], tokenizer, task=kind == "tasks") for kind in ("general", "tasks")}  # 两类完整验证。
    subset = {kind: evaluate_component(model, rows["validation"][kind][:4], tokenizer, task=kind == "tasks") for kind in ("general", "tasks")}  # CI明确只复算每类四条。
    samples = {"general": development(model, tokenizer), "tasks": development_tasks(model, rows["validation"]["tasks"], tokenizer)}  # 全部最佳实际回答。
    assert sha(source.read_bytes()) == source_hash, "基础检查点被覆盖"  # 原3020步保持独立。
    artifacts = {name: {"bytes": (OUT / name).stat().st_size, "sha256": sha((OUT / name).read_bytes())} for name in ("last_train.pt", "best_train.pt", "chat_fp16.pt")}  # 真正保存文件证据。
    report = {"status": "completed", "stage": "balanced_general_verified_sft", "config": vars(args), "completed_steps": step, "pretrain_step": 3020, "best_step": best_step, "best_score": best_score, "baseline": baseline, "early_stopping": {"patience": 2, "min_delta": 0.01, "bad_checks": bad_checks}, "stop_reason": "early_stopping" if stopped else "updates" if step == args.max_updates else "time", "stage_seconds": seconds, "learning_rate": 2e-5, "microbatch": 2, "accumulation": 4, "source_sha256": source_hash, "balanced_manifest_sha256": best["balanced_manifest_sha256"], "tokenizer_sha256": manifest["tokenizer_sha256"], "model_config": model.spec, "data_stats": manifest["stats"], "sampler": sampler, "seen_positions": seen, "family_record_counts": dict(family_counts), "exposure_sha256": sha(np.asarray(references, dtype=np.int64).tobytes()), "skipped_updates": skipped, "history": history, "training": training, "export_validation": exported, "export_ci_subset": subset, "export_samples": samples, "artifacts": artifacts, "limitations": "small general component still 91 parent groups; known task templates and partial equivalence checks; ten free-run tasks and five general answers are developer examples, not a final benchmark; record/loss balance does not mean equal gradient norms"}  # 不把流程完成说成可用聊天。
    (ROOT / "docs/training_runs/lesson55.json").write_bytes(dump(report))  # 旧报告保持。
    print("平衡SFT完成：", step, "最佳：", best_step, "停止：", report["stop_reason"], "秒：", seconds, flush=True)  # 不自动再开搜索分支。


def CounterLike():  # 固定字典便于保存全部十类的零计数。
    return {family: 0 for family in FAMILIES}  # 不依赖隐式缺省值。


if __name__ == "__main__":  # 导入采样与评估不会启动训练。
    main()  # 显式运行最多500更新或900秒，可早停。
