import json  # 保存逐项审阅记录与新数据版本。
from collections import Counter  # 分别统计会话、原组和任务类别。
from sft_batches import ROOT, load_tokenizer, encode_dialogue  # 保持原BPE及助手目标规则。
from prepare_chat_corpus import sha, dump, normalize  # 使用固定UTF8和LF字节。
from prepare_balanced55 import primary, equivalent  # 继续保护旧验证题的精确及部分等价身份。
DIRECTORY = ROOT / "data/chat56"  # 不覆盖旧数据或模型。
SYSTEM = "你是一个中文助手，请准确、简洁地回答问题。"  # 与原聊天模板一致。
MISSING_CONTEXT = {"28622", "01060", "18774", "47024", "05850", "41097", "45620", "16345", "35302", "48494", "11618", "07026", "08717", "48698", "14236", "06785", "19436"}  # 助手逐条读过主问题后的诊断标签，不是关键词分类结果。
HOLDS = {"39955": "最接近匹配词的判断标准不明确", "11115": "未标出加粗范围且答案主要为英文", "01212": "所要求的词与主谓宾结构关系含糊", "47162": "未标出需要替换的下划线范围", "34045": "未标出需要替换的下划线范围"}  # 暂不使用，不能武断当作全部事实错误。
REWRITES = {"05850": "请提供已知信息，以及你想验证的问题。", "41097": "请提供需要检查是否矛盾的文本。", "45620": "请提供需要提取重要短语的原文。", "35302": "请提供文章正文，我再帮你写一句适合作为推文的概括。", "22930": "当前只有文字输入。请描述图片的宽高，我可以据此判断横向或纵向。", "14236": "请提供说话者的原话和相关情境。", "06785": "请提供原文，我会删除倒数第二句。", "28527": "可以试试W2AX5；是否可用还要由平台检查。", "02435": "可以自拟缩写DLC，表示深度学习分类；这不是统一的标准缩写。"}  # 改写缺材料措辞及不应暗示已验证的唯一性或标准性。
SIGNALS = ("无法", "不能", "抱歉", "对不起", "人工智能")  # 只作为诊断检索词，不能直接自动删样本。


def lines(rows):  # 使用稳定的JSONL格式。
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")  # 保留完整会话。


def messages(*turns):  # 完整用户/助手对话前加固定系统消息。
    return [{"role": "system", "content": SYSTEM}] + [{"role": "user" if i % 2 == 0 else "assistant", "content": text} for i, text in enumerate(turns)]  # 不把标签-100写入输入。


def signal_counts(rows):  # 统计含某措辞的会话数，而不是词出现次数。
    return {word: sum(any(word in m["content"] for m in r["messages"] if m["role"] == "assistant") for r in rows) for word in SIGNALS}  # 同一会话多次出现只计一条。


def verify_new(row):  # 受控事实任务可核验，语言卡片只核对版本一致。
    answer, family = row["messages"][-1]["content"], row["family"]  # 标准标签，尚无模型预测。
    if "facts" in row:  # 不能只让元数据和答案彼此一致，而忽略真正输入。
        required = ("name",) if family == "memory_name" else ("place", "time") if family == "memory_update" else ("name", "place", "time")  # 地点更正会话只提供时间和地点，没有说出姓名。
        assert all(row["facts"][key] in row["messages"][1]["content"] for key in required), "元数据与用户原文不同"  # 回答必须来自输入中的资料。
        if family in ("grounded_qa", "memory_update"):  # 这两种任务还提供了活动字段。
            assert row["facts"]["activity"] in row["messages"][1]["content"], "活动与原文不同"  # 不能偷偷换事实标签。
    if family == "grounded_qa":  # 问题要求回答资料中的活动。
        assert answer == row["facts"]["activity"], "回答不符合给定资料"  # 不需要借助外部世界知识。
    elif family == "field_extract":  # JSON字段必须与记录一致。
        assert json.loads(answer) == {"姓名": row["facts"]["name"], "地点": row["facts"]["place"]}, "提取字段错误"  # 同时检查结构及内容。
    elif family == "memory_name":  # 当前会话的名字取自第一条用户消息。
        assert row["facts"]["name"] in row["messages"][1]["content"] and answer == row["facts"]["name"], "名字记忆标签错误"  # 不是永久记忆承诺。
    elif family == "memory_update":  # 最后使用更正后的地点，时间保持。
        facts = row["facts"]  # 原资料与更正事实都可追溯。
        assert facts["new_place"] in row["messages"][3]["content"] and answer == facts["time"] + "，" + facts["new_place"] + "。", "更正后的状态错误"  # 不把旧地点当作最终答案。
    else:  # 开放语言卡片不冒充可程序证明的事实。
        assert family in ("conversation", "explanation", "rewrite", "clarification") and answer == row["authored_answer"], "作者卡片版本不同"  # 只是与已审阅卡片一致，不是独立质量证明。


def original_rows(cards):  # 所有情境为本项目原创受控示例，不下载新增外部数据。
    result = []  # 相同情境的四种任务共用一个组。
    for index in range(64):  # 64个不同姓名及事实组合，不号称256份独立知识。
        facts = {"name": "安白晨冬林晴山竹"[index // 8] + "禾帆宁舟言松岚月"[index % 8], "place": ("松林书屋", "清泉公园", "河畔活动室", "青禾图书馆", "星光展厅", "南山教室", "白云书房", "晨光广场")[index % 8], "time": ("周一上午", "周二下午", "周三上午", "周四下午", "周五上午", "周六下午", "周日上午", "下周一下午")[index // 8], "activity": ("参加读书会", "归还图书", "练习书法", "画风景画", "参加合唱", "整理旧书", "练习朗读", "观看画展")[(index // 8 + index % 8) % 8]}  # 只在题中作为虚构资料给出。
        facts["new_place"] = ("松林书屋", "清泉公园", "河畔活动室", "青禾图书馆", "星光展厅", "南山教室", "白云书房", "晨光广场")[(index % 8 + 3) % 8]  # 更正地点一定不同。
        name, place, time, activity, new_place = (facts[k] for k in ("name", "place", "time", "activity", "new_place"))  # 为可读模板取值。
        group = sha(("scenario56:" + json.dumps(facts, ensure_ascii=False, sort_keys=True)).encode("utf-8"))  # 同情境所有变体必须同split。
        variants = {  # 四种任务的完整对话；相邻字符串依次为用户和助手。
            "grounded_qa": messages(f"资料：{name}计划在{time}到{place}{activity}。\n根据资料，{name}要做什么？", activity),  # 问给定资料中的活动。
            "field_extract": messages(f"请从这条记录提取姓名和地点，只输出JSON对象：{name}将在{time}前往{place}。", json.dumps({"姓名": name, "地点": place}, ensure_ascii=False, sort_keys=True)),  # 提取字段，不编造新事实。
            "memory_name": messages(f"这次对话里请称呼我{name}。", f"好的，我会在这次对话中称呼你{name}。", "我刚才让你怎么称呼我？", name),  # 当前会话里的名字记忆。
            "memory_update": messages(  # 三轮助手回答都保留，最终状态覆盖旧地点。
                f"请记住，我计划在{time}到{place}{activity}。",  # 用户给出时间、旧地点与活动。
                f"好的，计划是{time}在{place}{activity}。",  # 标准助手确认已有信息。
                f"更正一下，地点改为{new_place}，其他不变。",  # 用户只修改地点。
                f"好的，地点改为{new_place}。",  # 助手确认新地点。
                "现在时间和地点分别是什么？",  # 用户追问当前状态。
                time + "，" + new_place + "。",  # 时间保持，使用更正后的地点。
            ),  # 完整对话以助手答案结束。
        }  # 四种记录共用同一个情境组。
        for family, dialogue in variants.items():  # 四种任务共享情境组。
            result.append({"id": f"general56:{family}:{index:03d}", "group_id": group, "stratum": "scenario", "family": family, "facts": facts, "messages": dialogue, "review": "assistant template review plus all deterministic labels checked; fictional supplied facts, not world facts"})  # 明确审阅范围。
    for card in cards:  # 48张独立编写和阅读的语言卡片。
        result.append({"id": card["id"], "group_id": sha(card["id"].encode("utf-8")), "stratum": card["family"], "family": card["family"], "messages": messages(card["prompt"], card["answer"]), "authored_answer": card["answer"], "review": card["review"]})  # 不自动替换答案或扩增措辞。
    return result  # 数据量和独立组量分别统计。


def statistics(rows, tokenizer):  # 完整长度及回答目标分别核对。
    encoded = [encode_dialogue(r["messages"], tokenizer) for r in rows]  # 超长直接拒绝，不截断。
    return {"records": len(rows), "groups": len({r["group_id"] for r in rows}), "families": dict(Counter(r["family"] for r in rows)), "assistant_targets": sum(sum(y != -100 for y in item[1]) for item in encoded), "max_input_tokens": max(len(item[0]) for item in encoded), "signal_conversations": signal_counts(rows)}  # 关键词不是错误率。


def build():  # 本课只冻结数据，不训练模型。
    previous = ROOT / "data/chat55"  # 原两类验证文件保留。
    parent = json.loads((previous / "manifest.json").read_text(encoding="utf-8"))  # 核验父版本。
    payloads = {}  # 所有正式产物统一核对或首次写入。
    for name in ("general_train.jsonl", "general_validation.jsonl", "tasks_validation.jsonl"):  # 未打开测试正文。
        assert sha((previous / name).read_bytes()) == parent["files"][name], "父数据版本改变"  # 不沿用过期审核。
    old = [json.loads(line) for line in (previous / "general_train.jsonl").read_text(encoding="utf-8").splitlines()]  # 只审阅训练内容。
    originals = {r["group_id"]: r for r in old if r["variant"] == "original"}  # 原始问答及复述变体共用一次审阅决定。
    assert len(originals) == 91 and all(r["group_id"] in originals for r in old), "原组覆盖改变"  # 不能漏审某个变体组。
    assert MISSING_CONTEXT | HOLDS.keys() | REWRITES.keys() <= {r["id"].split(":")[-1] for r in originals.values()}, "审阅编号写错"  # 手工决定不能指向不存在的原组。
    audits, inherited = [], []  # 每条原组均留一条决定。
    for group, row in originals.items():  # 助手已逐条读过91个训练主问题和答案。
        number = row["id"].split(":")[-1]  # 与显式决定表匹配。
        decision = "hold" if number in HOLDS else "rewrite" if number in REWRITES else "keep"  # 不是根据信号命中自动裁决。
        audits.append({"id": row["id"], "group_id": group, "source_messages_sha256": sha(dump(row["messages"])), "decision": decision, "context_tag": "missing_material_clarification" if number in MISSING_CONTEXT else "text_only_image_boundary" if number == "22930" else "other", "reason": HOLDS.get(number, "缩短缺材料措辞或避免唯一性/标准性暗示" if decision == "rewrite" else "保留父审阅；本轮仅复核措辞与指令完整性，未重新核实全部世界事实"), "replacement": REWRITES.get(number)})  # keep不等于新增独立事实认证。
    by_group = {a["group_id"]: a for a in audits}  # 所有变体执行同一决定。
    for row in old:  # 父原文不改，派生版本可追溯。
        audit = by_group[row["group_id"]]  # 原组决定。
        if audit["decision"] == "hold":  # 暂不使用该原组所有变体。
            continue  # 不把旧验证补进训练。
        dialogue = [{**m, "content": audit["replacement"] if m["role"] == "assistant" and audit["decision"] == "rewrite" else m["content"]} for m in row["messages"]]  # 字面复述的两个助手回答同步改写。
        inherited.append({**row, "id": row["id"] + ":revision56", "parent_id": row["id"], "family": "inherited_general", "messages": dialogue, "audit_decision": audit["decision"]})  # 不伪装成原审核全文不变。
    payloads["audit_old_train.json"] = dump({"scope": "assistant read all 91 original training groups; inherited factual review, not expert re-verification; keyword signals are not rejection rules", "source_sha256": parent["files"]["general_train.jsonl"], "signals_before": signal_counts(old), "signals_after": signal_counts(inherited), "decisions": dict(Counter(a["decision"] for a in audits)), "context_tags": dict(Counter(a["context_tag"] for a in audits)), "reviews": audits})  # 旧错误与修改证据一起保留。
    cards = json.loads((DIRECTORY / "authored_cards.json").read_text(encoding="utf-8"))  # 原创卡片另留源文件。
    assert len(cards) == 48 and len({c["id"] for c in cards}) == 48 and all(c["review"] for c in cards), "卡片审阅缺失"  # 不扩充未经记录的卡片。
    new, tokenizer = original_rows(cards), load_tokenizer()  # 新模板与原BPE。
    validation = [json.loads(line) for name in ("general_validation.jsonl", "tasks_validation.jsonl") for line in (previous / name).read_text(encoding="utf-8").splitlines()]  # 只用于防泄漏，不移动或改写。
    protected = {equivalent(r) for r in validation}  # 原识别范围内的等价题。
    protected_prompts = {normalize(primary(r)) for r in validation}  # 共同追问模板不等于共同主问题。
    assert not any(equivalent(r) in protected or normalize(primary(r)) in protected_prompts for r in new), "新增主问题碰到旧验证"  # 新版本必须先处理冲突而非偷换验证。
    validation_groups = set()  # 先分组，再展开四个变体。
    for stratum in sorted({r["stratum"] for r in new}):  # 情境与四种语言卡片分别留出。
        groups = sorted({r["group_id"] for r in new if r["stratum"] == stratum})  # 按内容/身份摘要稳定排序。
        validation_groups.update(groups[:max(1, round(len(groups) * 0.2))])  # 每个层约20%，整组留出。
    split_rows = {"train": [r for r in new if r["group_id"] not in validation_groups], "validation": [r for r in new if r["group_id"] in validation_groups]}  # 同情境跨类别也不拆散。
    for row in new:  # 所有新标签及完整格式均核验。
        verify_new(row)  # 事实约束和语言卡片版本检查分开。
        encode_dialogue(row["messages"], tokenizer)  # 角色、错位、结束符、256上下文检查。
    for split, selected in split_rows.items():  # 两份新任务文件用于单独观察泛化。
        payloads["new_" + split + ".jsonl"] = lines(selected)  # 新验证不混入训练。
    combined = inherited + split_rows["train"]  # 未来的一般问答候选训练组件。
    payloads["general_train.jsonl"] = lines(combined)  # 本课没有用这些目标做梯度更新。
    for kind in ("general", "tasks"):  # 原有两类验证按字节保留。
        payloads[kind + "_validation_old.jsonl"] = (previous / (kind + "_validation.jsonl")).read_bytes()  # 不清理验证里的难题。
    manifest = {"format": "general_sft56_data_v1", "stage": "data_preparation_only_no_model_updates", "parent55_manifest_sha256": sha((previous / "manifest.json").read_bytes()), "authored_cards_sha256": sha((DIRECTORY / "authored_cards.json").read_bytes()), "tokenizer_sha256": sha((ROOT / "data/chat48/tokenizer/tokenizer.json").read_bytes()), "files": {name: sha(content) for name, content in payloads.items()}, "stats": {"new_train": statistics(split_rows["train"], tokenizer), "new_validation": statistics(split_rows["validation"], tokenizer), "general_train": statistics(combined, tokenizer), "inherited_after_review": statistics(inherited, tokenizer)}, "old_validation_sha256": {kind: parent["files"][kind + "_validation.jsonl"] for kind in ("general", "tasks")}, "grouping": "64 fictional scenarios, each shared by four families; 48 individually authored cards; stratified deterministic group holdout; shared templates and lexical items, not unseen-template generalization", "review_scope": "assistant-authored/read language cards and template review, all deterministic supplied-fact labels checked; no independent human/expert annotation", "limitations": "small synthetic curriculum; incomplete semantic dedup with inherited data; known development failures informed categories; new holdout is not a blind test; no causal explanation of refusals from keyword counts", "future_training": "not started; keep old-general, new-general-by-family, and verified-task validation separate; compare same3020 FP32 source, optimizer, LR, sampler, and update budget; do not mix old/new weighted scores across changed scopes", "terms": "new cards/templates authored for this project; inherited sources and model retain upstream noncommercial educational research restrictions"}  # 明确本课没有模型进展分数。
    payloads["manifest.json"] = dump(manifest)  # 版本与限制一起冻结。
    for name, content in payloads.items():  # 已冻结版本只读比较，首次才写。
        path = DIRECTORY / name  # 仅本课输出目录。
        if path.exists():  # 禁止静默替换已保存划分。
            assert path.read_bytes() == content, "数据版本改变，请创建新版本"  # 增量数据不应重分原留出组。
        else:  # 首次构建。
            path.write_bytes(content)  # UTF8/LF固定字节。
    return manifest  # 不加载模型，更不更新参数。


if __name__ == "__main__":  # 导入不构建数据。
    result = build()  # 显式运行只准备数据。
    print(json.dumps(result["stats"], ensure_ascii=False, indent=2))  # 真实条数及有效目标。
    print("新数据已冻结；本课没有追加模型训练。")  # 不把课程准备冒充聊天改善。
