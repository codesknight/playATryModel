from train_balanced55 import weighted_terms  # 检查正式训练的权重函数。
from chat_model import torch, F  # 使用双精度自动求导比较两种实现。


def check_objective():  # 验证微批累积与独立大批公式完全相同。
    generator = torch.Generator().manual_seed(55)  # 不改变正式训练的随机状态。
    full = torch.randn(8, 5, 3, generator=generator, dtype=torch.float64, requires_grad=True)  # 八条会话、五位置、三类。
    labels = torch.randint(0, 3, (8, 5), generator=generator)  # 独立目标编号。
    for row, count in enumerate((5, 5, 5, 5, 1, 1, 1, 5)):  # 任务长度刻意不相等。
        labels[row, count:] = -100  # 被忽略的位置不贡献直接损失。
    per = F.cross_entropy(full.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="none").view_as(labels)  # 独立逐位置公式。
    expected = 0.5 * per[:4].sum() / 20 + 0.125 * (per[4:].sum(1) / (labels[4:] != -100).sum(1)).sum()  # 一般token均值与四道任务均值各占一半。
    expected.backward()  # 大批公式一次反向。
    micro = full.detach().clone().requires_grad_(True)  # 相同分数，独立梯度缓冲。
    actual = sum(weighted_terms(micro[i:i + 2], labels[i:i + 2], 20, i < 4)[0] for i in range(0, 8, 2))  # 四个微批贡献相加。
    actual.backward()  # 同一个加权目标求导。
    error = float((full.grad - micro.grad).abs().max().item())  # 所有分数梯度比较。
    pooled = float((per.detach().sum() / (labels != -100).sum()).item())  # 全token等权是另一种目标。
    assert abs(expected.item() - actual.item()) < 1e-12 and error < 1e-12, "平衡目标累积错误"  # 不等长任务不能盲目用统一token池化替代。
    assert abs(expected.item() - pooled) > 1e-4, "示例未体现两种目标差异"  # 差异不意味着池化公式本身不合法。
    return {"balanced_loss": expected.item(), "micro_loss": actual.item(), "max_gradient_error": error, "pooled_token_loss_different_objective": pooled}  # 可用于课堂与CI。
