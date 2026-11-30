import json  # 保存不覆盖父版本的派生训练集。
import re  # 识别旧问答中可明确匹配的数值任务。
from collections import Counter  # 分别统计组件和任务族。
from sft_batches import ROOT, load_tokenizer, encode_dialogue  # 复用真实BPE及回答标签规则。
from prepare_chat_corpus import sha, dump, normalize  # 固定原文件和派生文件摘要。
from prepare_chat54 import verify_task  # 新课程的标签必须继续全量核验。
DIRECTORY = ROOT / "data/chat55"  # 不改旧问答或旧任务划分。
FAMILIES = ("add", "ascending", "count", "descending", "gcd", "minmax", "multiply", "reverse", "subtract", "unique")  # 固定十类轮转顺序。


def primary(row):  # 主问题用于精确跨集合检查。
    return next(m["content"] for m in row["messages"] if m["role"] == "user")  # 不把共同追问模板误当主问题泄漏。


def equivalent(row):  # 保守合并一部分明确的数学或序列等价输入。
    family = row.get("family")  # 旧一般问答没有程序化family字段。
    if family in ("add", "subtract", "multiply", "gcd"):  # 连减法也按无序操作数合并，宁可多保留在同组。
        return "numbers:" + json.dumps(sorted(row["payload"]))  # 交换律等价题不能跨集合。
    if family in ("ascending", "descending", "unique", "minmax"):  # 序列置换按同一多重集归组。
        return "sequence:" + json.dumps(sorted(row["payload"]))  # 去重原本与顺序有关，此处采用更保守的合并。
    if family in ("reverse", "count"):  # 文本重排也保守合并。
        return "text:" + "".join(sorted(row["payload"]))  # 不是把所有相同答案的题目混为一组。
    prompt = primary(row)  # 旧题先只识别明确的数值结构。
    values = [int(value) for value in re.findall(r"\d+", prompt)]  # 原问答可包含代码、日期等数字。
    if len(values) == 2 and re.search("最大公约数|乘积|乘以|的和|减去", prompt):  # 不把含两个数字的任意常识题都当算术。
        return "numbers:" + json.dumps(sorted(values))  # 与新任务使用相同身份空间。
    if len(values) >= 4 and re.search("排序|排列|升序|降序", prompt):  # 明确的数值排序题。
        return "sequence:" + json.dumps(sorted(values))  # 防止旧数列换序后出现在新验证题中。
    return "prompt:" + normalize(prompt)  # 其余只作精确首问检查，不声称语义去重完整。


def build():  # 模型更新前冻结两个组件及隔离规则。
    catalog_path = ROOT / "data/chat54/sft_catalog.json"  # 已登记且审阅的父组件。
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))  # 不新增未经审核的开放问答。
    source, parents = {}, {}  # 保留父文件摘要。
    for split in ("train", "validation"):  # 验证保留原始顺序与原消息。
        source[split] = {}  # 两种组件分开。
        for entry in catalog["components"][split]:  # 一般问答与可验证任务。
            kind = "general" if entry["kind"] == "general" else "tasks"  # 明确内部组件名。
            path = ROOT / entry["path"]  # 不读取测试正文。
            assert sha(path.read_bytes()) == entry["sha256"], "父组件版本改变"  # 不能沿旧审核决定悄悄换内容。
            source[split][kind] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]  # 原完整会话。
            parents[f"{kind}_{split}"] = entry  # 留存来源证明。
    validation = [row for rows in source["validation"].values() for row in rows]  # 两个组件的验证共同受保护。
    protected_keys = {equivalent(row) for row in validation}  # 对可识别任务使用更强等价键。
    protected_prompts = {normalize(primary(row)) for row in validation}  # 同时检查完全相同主问题。
    tokenizer, payloads, stats, excluded = load_tokenizer(), {}, {}, []  # 固定数据、实际排除记录及统计。
    for kind in ("general", "tasks"):  # 不把较大的任务库直接连接后统一洗牌。
        bad_groups = {r["group_id"] for r in source["train"][kind] if equivalent(r) in protected_keys or normalize(primary(r)) in protected_prompts}  # 训练侧整组排除，不移动验证题。
        for split in ("train", "validation"):  # 验证原消息一字不改。
            rows = []  # 仅生成本课派生版本。
            for row in source[split][kind]:  # 保持父记录顺序可追溯。
                if split == "train" and row["group_id"] in bad_groups:  # 一条碰到验证保护键，同父组全部排除。
                    excluded.append({"kind": kind, "id": row["id"], "parent_group_id": row["group_id"], "reason": "protected_validation_equivalence_or_exact_prompt", "key": equivalent(row)})  # 不隐藏排除数量。
                    continue  # 验证题不能拿来补训练量。
                if kind == "tasks":  # 可验证任务所有标签继续核对。
                    verify_task(row)  # 不把父版本完整性当作标签正确性的替代。
                encode_dialogue(row["messages"], tokenizer)  # 原完整角色与回答长度合格。
                rows.append({**row, "equivalence_group": sha(equivalent(row).encode("utf-8"))})  # 原group_id也保留，不丢来源。
            name = f"{kind}_{split}.jsonl"  # 四个文件分别保存。
            payloads[name] = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")  # 消息内容不改。
            stats[f"{kind}_{split}"] = {"rows": len(rows), "parent_groups": len({r["group_id"] for r in rows}), "equivalence_groups": len({r["equivalence_group"] for r in rows}), "families": dict(Counter(r["family"] for r in rows)) if kind == "tasks" else None}  # 不把所有行当独立知识。
            if split == "validation":  # 对照父文件确保验证内容与顺序保持。
                assert [r["messages"] for r in rows] == [r["messages"] for r in source[split][kind]], "验证消息被改变"  # 禁止用清理之名换容易题。
    manifest = {"format": "balanced_sft55_data_v1", "parent_catalog_sha256": sha(catalog_path.read_bytes()), "parents": parents, "stats": stats, "excluded_train": excluded, "files": {name: sha(data) for name, data in payloads.items()}, "families": list(FAMILIES), "domain_record_counts_per_update": {"general": 4, "tasks": 4}, "loss_weights": {"general": 0.5, "tasks": 0.5}, "task_family_sampling": "four consecutive families per update, round-robin; ten families equal over five updates; within family shuffled records", "loss_definition": "0.5 general valid-token mean + 0.5 mean of four per-task-record valid-token means; not a pooled-token objective", "validation_selection": "0.5 general token mean + 0.5 macro mean over ten family per-record CE means; candidate eligible only if both components no worse than initial", "limitations": "recognized arithmetic/sequence/text equivalence and exact prompts only; incomplete general semantic dedup; task validation shares known templates; old test unopened", "tokenizer_sha256": sha((ROOT / "data/chat48/tokenizer/tokenizer.json").read_bytes())}  # 训练前固定规则，不按生成效果改权重。
    payloads["manifest.json"] = dump(manifest)  # 审阅来源和隔离策略一起冻结。
    for name, data in payloads.items():  # 新目录不覆盖旧课。
        path = DIRECTORY / name  # 仅本课明确生成文件。
        path.parent.mkdir(exist_ok=True)  # 建立目录。
        if path.exists():  # 已冻结后只能核对。
            assert path.read_bytes() == data, "派生数据改变，请另建版本"  # 不静默重新划分。
        else:  # 首次生成。
            path.write_bytes(data)  # 固定LF字节。
    return manifest  # 不执行训练。


if __name__ == "__main__":  # 导入不写数据或更新模型。
    manifest = build()  # 先完成训练侧等价题排除。
    print(json.dumps(manifest["stats"], ensure_ascii=False, indent=2))  # 显示实际保留规模。
    print("排除训练记录：", len(manifest["excluded_train"]))  # 排除原因在清单中逐条保存。
