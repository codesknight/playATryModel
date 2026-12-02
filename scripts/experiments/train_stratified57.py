import json  # 保存冻结方案、分项指标及全部原始回答。
import shutil  # 最佳和最后相同位置时保留相同文件字节。
from collections import Counter  # 分别记录实际类别曝光。
from time import perf_counter  # 在完整累积组边界检查预算。
import numpy as np  # 重放每个池的确定性排列。
from train_balanced55 import make_batches, update, evaluate_component, development_tasks, FAMILIES, SYSTEM  # 损失和更新与第55课完全相同。
from train_chat_sft import development, reply  # 多轮生成使用模型自己的真实历史。
from chat_model import ChatLM, torch  # 相同30M结构。
from sft_batches import ROOT, load_tokenizer, encode_dialogue  # 复用6400词BPE与助手标签。
from prepare_general56 import verify_new  # 受控资料答案按给定输入检查。
from prepare_balanced55 import equivalent  # 保持既有的部分等价输入保护。
from prepare_chat_corpus import sha, dump  # 固定字节摘要。
from bounded_recurrent import cpu_tree  # 保存完整FP32参数和优化器。
OUT, DIRECTORY = ROOT / "model/lesson57", ROOT / "data/chat57"  # 本课独立输出，不覆盖旧分支。
CARDS = ("conversation", "explanation", "rewrite", "clarification")  # 语言卡内部轮转。
FACTS, MEMORY = ("grounded_qa", "field_extract"), ("memory_name", "memory_update")  # 两种资料与两种记忆任务。
GENERAL = ("inherited_general",) + CARDS + FACTS + MEMORY  # 九种实际一般训练类别。
POOL_NAMES = ("general_all",) + FAMILIES + GENERAL  # 任务池编号固定，两个分支任务流相同。
BRANCHES = ("uniform", "stratified")  # 固定实验顺序，单次种子不是多次统计试验。


def load_data():  # 两个分支使用完全相同的数据版本。
    directory = ROOT / "data/chat56"  # 只读上一课冻结产物。
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))  # 审阅和分组证据。
    for name, digest in manifest["files"].items():  # 不沿用被改写的数据。
        assert sha((directory / name).read_bytes()) == digest, "第56课文件改变"  # 先验证后训练。
    def read(path):  # 每条记录是一段完整会话。
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]  # 不读取测试正文。
    rows = {"general": read(directory / "general_train.jsonl"), "old_validation": read(directory / "general_validation_old.jsonl"), "new_validation": read(directory / "new_validation.jsonl"), "task_validation": read(directory / "tasks_validation_old.jsonl")}  # 验证范围分开保存。
    task = ROOT / "data/chat55/tasks_train.jsonl"  # 继续使用排除四条等价题后的635条任务。
    parent = json.loads((task.parent / "manifest.json").read_text(encoding="utf-8"))  # 原任务训练摘要。
    assert sha(task.read_bytes()) == parent["files"][task.name], "任务训练版本改变"  # 两分支不能换题。
    rows["tasks"] = read(task)  # 验证任务不放进训练。
    protected = {equivalent(r) for key in ("old_validation", "new_validation", "task_validation") for r in rows[key]}  # 三份留出共同受保护。
    assert not {equivalent(r) for key in ("general", "tasks") for r in rows[key]} & protected, "训练与留出冲突"  # 仅部分语义等价检查，不冒充完整语义去重。
    tokenizer = load_tokenizer()  # 不重建分词器。
    pools = {"general_all": list(range(len(rows["general"])))}  # A分支均匀取记录。
    for family in FAMILIES + GENERAL:  # 其余池保留独立数据游标。
        kind = "tasks" if family in FAMILIES else "general"  # 可验证任务和一般组件分开。
        pools[family] = [i for i, r in enumerate(rows[kind]) if r["family"] == family]  # 引用真实组件内行号。
        assert pools[family], "采样池为空"  # 不能把缺少类别当均衡。
    return rows, tokenizer, manifest, pools  # 核验与训练复用同一实现。


def freeze_plan(manifest):  # 在看到训练结果之前固定方案。
    spec = {"format": "stratified57_plan_v1", "parent56_sha256": sha((ROOT / "data/chat56/manifest.json").read_bytes()), "task_train_sha256": sha((ROOT / "data/chat55/tasks_train.jsonl").read_bytes()), "tokenizer_sha256": manifest["tokenizer_sha256"], "branches": list(BRANCHES), "source": "model/lesson54/best_train.pt", "pretrain_step": 3020, "learning_rate": 2e-5, "betas": [0.9, 0.95], "weight_decay": 0.01, "seed": 1555, "sampler_seed": 1550, "microbatch": 2, "accumulation": 4, "per_branch_max_updates": 500, "per_branch_max_seconds": 400, "experiment_max_seconds": 900, "checks": [0, 50, 100, 200, 350, 500], "early_stopping": False, "uniform": "4 general records from all355, without replacement within each shuffled epoch", "stratified": "1 inherited + 1 rotating language-card family + 1 alternating supplied-fact family + 1 alternating memory family", "tasks": "4 rotating task families, identical streams in both branches", "training_loss": "unchanged lesson55: 0.5 general valid-token mean + 0.5 mean of four task-record CE means", "selection": "0.25 old-general token CE + 0.25 new-general eight-family macro record CE + 0.5 task ten-family macro record CE; each of three components must be no worse than stage0", "limitations": "single seed; same update cap and record count, not equal target-token/FLOP budgets; validation and samples are development data, not blind test; branch order may affect wall time"}  # 不用结果倒推选优权重。
    DIRECTORY.mkdir(exist_ok=True)  # 本课只增加方案文件。
    path, content = DIRECTORY / "experiment.json", dump(spec)  # 作为完整状态恢复版本依据。
    if path.exists():  # 结果出现后禁止静默改方案。
        assert path.read_bytes() == content, "实验方案改变"  # 要改需另建版本。
    else:  # 首次启动前写入。
        path.write_bytes(content)  # 固定UTF8/LF。
    return spec  # 可由只读脚本复核。


def initial_sampler():  # 每个分支从相同任务进度开始。
    return {"pools": {name: {"epoch": 0, "offset": 0} for name in POOL_NAMES}, "general_turn": 0, "task_turn": 0}  # 未用的池保持零游标。


def select_records(state, branch, rows, pools):  # 纯函数式取数，更新成功后才提交。
    pending = {"pools": {k: dict(v) for k, v in state["pools"].items()}, "general_turn": state["general_turn"], "task_turn": state["task_turn"]}  # 不修改原状态。
    turn = pending["general_turn"]  # 每组推进一次类别轮转。
    general = ["general_all"] * 4 if branch == "uniform" else ["inherited_general", CARDS[turn % 4], FACTS[turn % 2], MEMORY[turn % 2]]  # B固定四槽，不宣称九类逐类等权。
    schedule = general + [FAMILIES[(pending["task_turn"] + i) % 10] for i in range(4)]  # 外层仍是四一般四任务。
    selected, refs = [], []  # 固定布局供原损失函数使用。
    for pool in schedule:  # 每个池内逐轮洗牌，不总抽第一条。
        code, cursor = POOL_NAMES.index(pool), pending["pools"][pool]  # 池编号在两分支相同。
        order = np.random.default_rng(1550 + code * 1000 + cursor["epoch"]).permutation(len(pools[pool]))  # 保持任务流完全一致。
        index = pools[pool][int(order[cursor["offset"]])]  # 真正组件行号。
        selected.append(rows["tasks" if pool in FAMILIES else "general"][index])  # 不使用留出会话。
        refs.append((code, cursor["epoch"], index))  # 可重建成功曝光。
        cursor["offset"] += 1  # 暂存新的池位置。
        if cursor["offset"] == len(pools[pool]):  # 当前池已遍历完整一轮。
            pending["pools"][pool] = {"epoch": cursor["epoch"] + 1, "offset": 0}  # 下一次换确定性新排列。
    pending["general_turn"] += 1  # 分类轮转只在成功后提交。
    pending["task_turn"] += 4  # 下一组继续四个任务族。
    return pending, selected, refs  # 溢出重试同组，不前移正式游标。


def metrics(model, rows, tokenizer):  # 三个范围分别完整前向验证。
    return {"old_general": evaluate_component(model, rows["old_validation"], tokenizer), "new_general": evaluate_component(model, rows["new_validation"], tokenizer, task=True), "tasks": evaluate_component(model, rows["task_validation"], tokenizer, task=True)}  # 新一般复用按family求宏平均的实现。


def selection(values, baseline=None):  # 训练前声明的三项选择规则。
    components = [values["old_general"]["token_loss"], values["new_general"]["macro_record_ce"], values["tasks"]["macro_record_ce"]]  # 新旧范围不混淆。
    eligible = baseline is None or all(a <= b for a, b in zip(components, baseline))  # 每项不劣于同一基础起点。
    return 0.25 * components[0] + 0.25 * components[1] + 0.5 * components[2], eligible, components  # 总一般权重0.5，但不是第55课旧分数。


def new_samples(model, rows, tokenizer):  # 新资料样例必须真实逐轮生成。
    output = []  # 每类固定一条，包括错误输出。
    for family in CARDS + FACTS + MEMORY:  # 八类顺序在训练前固定。
        row = min((r for r in rows if r["family"] == family), key=lambda r: r["id"])  # 不是挑最好看的题。
        history, turns = [], []  # 每条会话独立历史。
        for message in row["messages"]:  # 标准助手消息不能进入生成输入。
            if message["role"] == "system":  # 保持原系统提示。
                history.append(message)  # 用户实际可见的上下文。
            elif message["role"] == "user":  # 只提供真实问题。
                history.append(message)  # 新的用户轮次。
                try:  # 早期模型乱码重编码后可能使真实多轮历史超长。
                    generated = reply(model, tokenizer, history, max_new=48)  # 使用此前模型自己的回答。
                except AssertionError as error:  # 不静默裁掉历史，也不让一个开发样例中断训练。
                    if "聊天历史超长" not in str(error):  # 其他断言仍是必须处理的程序错误。
                        raise  # 不掩盖无关故障。
                    turns.append({"prompt": message["content"], "text": "", "tokens": 0, "stop_reason": "context_limit", "error": str(error)})  # 原样记为未完成，不冒充正常结束。
                    break  # 此会话不再继续生成后续轮。
                turns.append({"prompt": message["content"], **generated})  # 全部回答原样保留。
                history.append({"role": "assistant", "content": generated["text"]})  # 不用标准答案修正历史。
        passed = None  # 开放卡片不以字符串相等充当语言质量评分。
        if family in FACTS + MEMORY:  # 受控题可检查最终实际回答。
            candidate = {**row, "messages": row["messages"][:-1] + [{"role": "assistant", "content": turns[-1]["text"]}]}  # 元数据保留标准给定事实。
            try:  # 严格内容与格式，不删多余解释。
                assert len(turns) == sum(m["role"] == "user" for m in row["messages"]) and turns[-1]["stop_reason"] != "context_limit", "会话没有完成"  # 历史超长不能算最终题回答。
                verify_new(candidate)  # 仅判最终回答；真实中间回答在turns中另行展示。
                passed = True  # 合格。
            except (AssertionError, ValueError, TypeError, KeyError):  # 格式和内容错误均失败。
                passed = False  # 不跳过坏样例。
        output.append({"id": row["id"], "family": family, "turns": turns, "expected_final": row["messages"][-1]["content"], "structured_final_passed": passed})  # 仅开发样例，不是全验证整题准确率。
    return output  # 每个检查点都使用同一题号。


def run_branch(branch, saved, rows, tokenizer, pools, spec, experiment_start, source_hash):  # 每个分支重新从相同FP32参数开始。
    torch.manual_seed(1555)  # 分支初始化随机状态相同。
    model = ChatLM(**saved["model_config"]).cuda()  # 结构不变。
    model.load_state_dict(saved["model_state"])  # 不从另一个分支继承参数。
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(0.9, 0.95), weight_decay=0.01)  # 相同新SFT优化器。
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)  # 相同初始动态缩放。
    sampler, seen, counts, refs, history, training = initial_sampler(), {"general": 0, "tasks": 0}, Counter(), [], [], []  # 各分支独立统计。
    step, skipped, best_score, best_step, baseline = 0, 0, float("inf"), 0, None  # 起点也是候选。
    start = perf_counter()  # 分支计时包括起点评估与周期保存。
    def checkpoint():  # 所有指标在固定留出范围上。
        nonlocal baseline, best_score, best_step  # 管理分支最佳。
        value = metrics(model, rows, tokenizer)  # 三个范围不互相替代。
        score, eligible, components = selection(value, baseline)  # 基础起点门槛固定。
        if baseline is None:  # 第一次更新前建立分项门槛。
            baseline = components  # 三项都保存。
        improved = eligible and score < best_score  # 不要求必须选最后一步。
        if improved:  # 起点或新的合格最佳。
            best_score, best_step = score, step  # 当前SFT局部步数。
        samples = {"general": development(model, tokenizer), "new_general": new_samples(model, rows["new_validation"], tokenizer), "tasks": development_tasks(model, rows["task_validation"], tokenizer)}  # 所有真实回答保留。
        history.append({"step": step, "metrics": value, "score": score, "eligible": eligible, "samples": samples, "seconds": perf_counter() - start})  # 不只记录好看的阶段。
        state = {"format": "chat_stratified57_train_v1", "branch": branch, "model_config": model.spec, "model_state": cpu_tree(model.state_dict()), "optimizer_state": cpu_tree(optimizer.state_dict()), "scaler_state": scaler.state_dict(), "step": step, "pretrain_step": 3020, "sampler": sampler, "seen_positions": dict(seen), "family_record_counts": dict(counts), "parent_checkpoint_sha256": source_hash, "experiment_sha256": sha((DIRECTORY / "experiment.json").read_bytes()), "data_sha256": spec["parent56_sha256"], "tokenizer_sha256": spec["tokenizer_sha256"], "torch_rng_state": torch.get_rng_state(), "cuda_rng_states": torch.cuda.get_rng_state_all(), "best_score": best_score, "best_step": best_step, "baseline": baseline}  # 保存采样与训练完整状态。
        torch.save(state, OUT / f"{branch}_last_train.pt")  # 最新真实进度。
        if improved:  # 最佳恰好为最后时文件相同，可作为内容别名交付。
            shutil.copyfile(OUT / f"{branch}_last_train.pt", OUT / f"{branch}_best_train.pt")  # 保留完整状态字节。
        print(f"{branch} step={step} old={components[0]:.6f} new_macro={components[1]:.6f} task_macro={components[2]:.6f} score={score:.6f} best={best_step}", flush=True)  # 分项进展可见。
        for case in samples["general"]:  # 固定一般问题及多轮追问。
            for turn in case:  # 包括拒答与错误。
                print(repr(turn["prompt"]), "=>", repr(turn["text"]), flush=True)  # 不人工修正。
    checkpoint()  # 更新前的相同基础起点。
    while step < 500 and perf_counter() - start < 400 and perf_counter() - experiment_start < 900:  # 固定步数/分支/全实验时间上限。
        pending, selected, references = select_records(sampler, branch, rows, pools)  # 仅采样方式不同。
        batches = make_batches(selected, tokenizer)  # 微批2，累积4。
        for attempt in range(3):  # 溢出重试同组。
            success, components, norm = update(model, optimizer, scaler, batches)  # 原第55课损失及更新函数。
            if success:  # 成功才推进数据。
                break  # 不重复更新。
            skipped += 1  # 尝试不计正式step。
        else:  # 不无限重试。
            raise RuntimeError("同一批连续三次溢出")  # 已保存进度保持。
        step, sampler = step + 1, pending  # 提交全部池状态。
        refs.extend(references)  # 记录真实成功曝光。
        seen["general"] += sum(int((y != -100).sum().item()) for _, y in batches[:2])  # 真实一般目标量。
        seen["tasks"] += sum(int((y != -100).sum().item()) for _, y in batches[2:])  # 相同任务流的目标量应一致。
        counts.update(r["family"] for r in selected)  # 九类一般及十族任务各自统计。
        training.append({"step": step, **components, "gradient_norm": norm})  # 保留两类原始训练损失。
        if step % 50 == 0:  # 训练进度。
            print(branch, "train", step, components, flush=True)  # 不把批损失冒充验证。
        if step in (50, 100, 200, 350, 500):  # 不根据中途生成临时增删位置。
            checkpoint()  # 不用早停让两分支主动获得不同更新预算。
    if history[-1]["step"] != step:  # 时间截止可能出现在中间。
        checkpoint()  # 完成必要收尾，不启动新更新。
    seconds = perf_counter() - start  # 导出单独计在全实验时长内。
    best = torch.load(OUT / f"{branch}_best_train.pt", map_location="cpu", weights_only=True)  # 导出真正的最佳候选。
    export = {"format": "chat_stratified57_inference_v1", "branch": branch, "model_config": model.spec, "model_state": {k: v.half() for k, v in best["model_state"].items()}, "step": best_step, "pretrain_step": 3020, "tokenizer_sha256": spec["tokenizer_sha256"], "system": SYSTEM, "stage": "sampling_comparison_pilot_not_chat_acceptance"}  # 不含优化器，约60MB。
    torch.save(export, OUT / f"{branch}_fp16.pt")  # 两分支可独立体验。
    model.load_state_dict(export["model_state"])  # 检查实际FP16舍入后的权重。
    exported = metrics(model, rows, tokenizer)  # 三范围全量验证。
    subset = {kind: evaluate_component(model, rows[key][:4], tokenizer, task=kind != "old_general") for kind, key in (("old_general", "old_validation"), ("new_general", "new_validation"), ("tasks", "task_validation"))}  # CI明确每范围四条。
    samples = {"general": development(model, tokenizer), "new_general": new_samples(model, rows["new_validation"], tokenizer), "tasks": development_tasks(model, rows["task_validation"], tokenizer)}  # 最佳实际导出回答。
    return {"completed_steps": step, "best_step": best_step, "best_score": best_score, "baseline": baseline, "stage_seconds": seconds, "stop_reason": "updates" if step == 500 else "time", "sampler": sampler, "seen_positions": seen, "family_record_counts": dict(counts), "exposure_sha256": sha(np.asarray(refs, dtype=np.int64).tobytes()), "task_exposure_sha256": sha(np.asarray([r for r in refs if 1 <= r[0] <= 10], dtype=np.int64).tobytes()), "skipped_updates": skipped, "history": history, "training": training, "export_validation": exported, "export_ci_subset": subset, "export_samples": samples}  # 全部结果独立于其他分支。


def main():  # 一次有明确上限的两分支实验。
    assert torch.cuda.is_available(), "正式实验需要CUDA"  # 不在CPU意外长训练。
    torch.set_num_threads(4)  # 限制CPU线程。
    torch.backends.cuda.matmul.allow_tf32 = False  # 与旧评估精度一致。
    rows, tokenizer, manifest, pools = load_data()  # 先检查数据再更新模型。
    spec = freeze_plan(manifest)  # 方案在任何更新之前保存。
    OUT.mkdir(exist_ok=True)  # 独立输出目录。
    assert not any(OUT.glob("*_train.pt")), "本课训练状态已存在，拒绝覆盖"  # 不在重跑中悄悄抹掉原结果。
    source = ROOT / spec["source"]  # 固定3020步基础来源。
    source_hash = sha(source.read_bytes())  # FP32源文件完整摘要。
    previous = json.loads((ROOT / "docs/training_runs/lesson54.json").read_text(encoding="utf-8"))  # 已交付来源证据。
    assert source_hash == previous["artifacts"]["best_train.pt"]["sha256"], "来源权重改变"  # 不使用旧SFT权重。
    saved = torch.load(source, map_location="cpu", weights_only=True)  # 两分支共用只读CPU源参数。
    assert saved["step"] == 3020, "基础累计步数错误"  # 与第55课相同起点。
    started, branches = perf_counter(), {}  # 全实验预算从两分支前开始。
    for branch in BRANCHES:  # 预先固定顺序，不看结果决定是否跑另一个。
        assert perf_counter() - started < 900, "全实验预算已用完，不能启动新分支"  # 不扩预算追结果。
        branches[branch] = run_branch(branch, saved, rows, tokenizer, pools, spec, started, source_hash)  # 每组最多500更新。
        torch.cuda.empty_cache()  # 不保留上个GPU模型。
    winner = min(BRANCHES, key=lambda b: branches[b]["best_score"])  # 相同预定选择指标。
    shutil.copyfile(OUT / f"{winner}_fp16.pt", OUT / "chat_fp16.pt")  # 默认本课路径指向选中分支。
    assert sha(source.read_bytes()) == source_hash, "基础来源被改写"  # 原权重保持。
    names = [f"{b}_{suffix}.pt" for b in BRANCHES for suffix in ("last_train", "best_train", "fp16")] + ["chat_fp16.pt"]  # 四份完整状态和两个推理分支。
    artifacts = {name: {"bytes": (OUT / name).stat().st_size, "sha256": sha((OUT / name).read_bytes())} for name in names}  # 实际文件证据。
    report = {"status": "completed", "stage": "same_data_sampling_comparison", "completed_steps": sum(v["completed_steps"] for v in branches.values()), "pretrain_step": 3020, "best_branch": winner, "best_step": branches[winner]["best_step"], "best_score": branches[winner]["best_score"], "source_sha256": source_hash, "experiment_sha256": sha((DIRECTORY / "experiment.json").read_bytes()), "model_config": saved["model_config"], "spec": spec, "branches": branches, "experiment_seconds": perf_counter() - started, "artifacts": artifacts, "limitations": spec["limitations"]}  # 总1000更新不等于任一模型SFT1000步。
    (ROOT / "docs/training_runs/lesson57.json").write_bytes(dump(report))  # 不覆盖旧报告。
    print("两分支完成，选中：", winner, "局部最佳：", report["best_step"], "实验累计更新：", report["completed_steps"], "秒：", report["experiment_seconds"], flush=True)  # 不自动追加更多训练。


if __name__ == "__main__":  # 导入采样与验证不会训练。
    main()  # 显式运行才使用最多1000次合计更新。
