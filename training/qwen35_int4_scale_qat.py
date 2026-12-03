"""Fine-tune the per-row scales of signed INT4 attention weights in PyTorch."""

from argparse import ArgumentParser
from pathlib import Path
import random
import sys
import time

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from qwen35_decode_study import load_model, prompt_ids, template_and_tokenizer, write_report


TRAIN = (
    ("日本的首都是哪座城市？只写城市名。", "东京"),
    ("澳大利亚的首都是哪座城市？只写城市名。", "堪培拉"),
    ("太阳系中体积最大的行星是哪颗？只写名称。", "木星"),
    ("太阳是一颗恒星还是行星？只写类别。", "恒星"),
    ("月球围绕哪个天体公转？只写名称。", "地球"),
    ("月球明亮的一面主要反射什么光？", "太阳光"),
    ("海豚是鱼类还是哺乳动物？只写类别。", "哺乳动物"),
    ("蝙蝠属于哪类脊椎动物？只写类别。", "哺乳动物"),
    ("金鱼主要用什么器官呼吸？", "鳃"),
    ("植物通常用哪个部位从土壤吸收水分？", "根"),
    ("大多数鸟类通过什么方式繁殖？", "卵生"),
    ("一个三角形有几条边？只写数字。", "3"),
    ("一米等于多少厘米？只写数字。", "100"),
    ("一小时等于多少分钟？只写数字。", "60"),
    ("4 加 4 等于几？只回答数字。", "8"),
    ("3 加 4 等于几？只回答数字。", "7"),
    ("1 加 5 等于几？只回答数字。", "6"),
    ("9 减 3 等于几？只回答数字。", "6"),
    ("8 减 6 等于几？只回答数字。", "2"),
    ("2 乘 3 等于几？只回答数字。", "6"),
    ("用一句话向初次见面的朋友打招呼。", "你好，很高兴认识你！"),
    ("早上好。", "早上好！有什么我可以帮你的吗？"),
    ("Good afternoon!", "Good afternoon! How can I help you?"),
    ("谢谢你帮我！", "不客气，很高兴能帮到你！"),
    ("你知道超级马里奥吗？", "知道。超级马里奥是任天堂旗下的电子游戏系列，马里奥是其中的主要角色。"),
    ("你知道俄罗斯方块吗？", "知道。俄罗斯方块是一款益智游戏，玩家要拼接不断落下的方块来消除整行。"),
    ("你了解宝可梦吗？", "了解。宝可梦是一个游戏系列，玩家可以捕捉、训练宝可梦，并用它们对战。"),
    ("你知道象棋吗？", "知道。中国象棋是一种双人棋类游戏，目标是将死对方的将或帅。"),
    ("你知道长城吗？", "知道。长城是中国古代修建的一系列防御工程，绵延在中国北方。"),
    ("你了解光合作用吗？", "了解。植物利用光能，把水和二氧化碳转化为有机物，并释放氧气。"),
    ("简单介绍一下地球的大气层。", "大气层是包围地球的气体层，主要成分是氮气和氧气。"),
    ("为什么桌上的湿布放一段时间会变干？", "湿布里的水会蒸发成水蒸气并散到空气中，所以湿布逐渐变干。"),
    ("什么是操作系统？请简要解释。", "操作系统是管理计算机硬件和软件资源的系统软件，也为应用程序提供运行环境。"),
    ("用一句话介绍一本字典有什么用。", "字典可以用来查询词语的读音、含义和用法。"),
    ("《最终幻想》初作由哪家日本游戏公司开发？", "史克威尔（Square）。"),
    ("一句话介绍 1987 年在日本发售的游戏《最终幻想》。", "《最终幻想》是史克威尔开发的一款角色扮演游戏，也是该系列的初作。"),
    ("《最终幻想》是什么类型的系列，初作是哪一年发布的？", "它是日本的角色扮演游戏系列，初作于1987年发售。"),
    ("请把‘再见’写两遍，中间用逗号分隔。", "再见，再见"),
    ("Name the season that comes after summer. One word.", "Autumn"),
    ("What do bees make from nectar?", "Honey."),
)

VALIDATION = (
    ("英国的首都是哪座城市？只写城市名。", "伦敦"),
    ("5 加 4 等于几？只回答数字。", "9"),
    ("一份账单有七元，再加两元一共多少元？只写数字。", "9"),
    ("企鹅通常能飞吗？用一句话回答。", "企鹅不能飞，但擅长在水中游泳。"),
    ("你知道围棋吗？", "知道。围棋是一种双人棋类游戏，双方在棋盘上落子以围取更多区域。"),
    ("Explain what an umbrella is used for in one sentence.", "An umbrella is used to shield a person from rain or sunlight."),
)


def balanced_examples():
    extra = (
        ("请简要介绍《最终幻想》系列的类型、创作者和初作。", "《最终幻想》是日本的角色扮演游戏系列，由坂口博信创作，初作于1987年发售。"),
        ("《最终幻想》系列的创作者是谁？只写人名。", "坂口博信"),
        ("史克威尔在1987年推出的《最终幻想》初作是什么类型？", "角色扮演游戏。"),
        ("什么是火山？用一句话解释。", "火山是地壳上可以喷出岩浆、气体或火山灰的构造。"),
        ("怎样区分昆虫和蜘蛛？", "昆虫有六条足，蜘蛛有八条足。"),
        ("土星周围最明显的结构是什么？", "行星环。"),
        ("金星和地球，哪个更接近太阳？", "金星。"),
        ("海王星在太阳系最外侧吗？", "是的，海王星是目前公认的八大行星中离太阳最远的一颗。"),
        ("用一句话介绍蜘蛛。", "蜘蛛属于蛛形纲，有八条足。"),
        ("雨后的彩虹通常是怎么形成的？", "太阳光进入空气中的水滴后发生折射和反射，不同颜色的光被分开，形成彩虹。"),
        ("你知道电梯吗？", "知道。电梯是一种在建筑物不同楼层之间运输人员或货物的设备。"),
        ("你了解望远镜吗？", "了解。望远镜能收集来自远处物体的光或其他电磁波，帮助人们观测它们。"),
        ("你知道象牙塔这个说法吗？", "知道。它通常比喻脱离实际社会生活的封闭学术或艺术环境。"),
        ("打招呼时，朋友说‘下午好’，你怎么回应？", "下午好！"),
        ("Hello, can we chat?", "Of course! What would you like to talk about?"),
        ("What color is a ripe banana? Answer in one word.", "Yellow."),
        ("Which ocean is the largest? Only give its name.", "Pacific Ocean."),
        ("What do we call water in its solid form?", "Ice."),
        ("The chemical symbol for oxygen is what?", "O."),
        ("How many wheels does a standard bicycle have?", "Two."),
        ("一千克等于多少克？只写数字。", "1000"),
        ("一个直角是多少度？只写数字。", "90"),
        ("法国和日本，哪一个位于亚洲？只写国名。", "日本"),
    )
    rng = random.Random(532)
    arithmetic = []
    for result in range(2, 17):
        choices = [(left, result-left) for left in range(1, 10) if 1 <= result-left <= 9
                   and (left, result-left) not in {(2, 3), (3, 2), (5, 4), (4, 5), (6, 3), (3, 6)}]
        for left, right in rng.sample(choices, min(3, len(choices))):
            arithmetic.append((f"{left} 加 {right} 等于几？只回答数字。", str(result)))
    for result in range(1, 10):
        choices = [(result+right, right) for right in range(2, 10)
                   if (result+right, right) not in {(12, 7), (7, 2), (16, 8)}]
        for left, right in rng.sample(choices, 3):
            arithmetic.append((f"{left} 减 {right} 等于几？只回答数字。", str(result)))
    validation = VALIDATION + (
        ("6 加 3 等于几？只回答数字。", "9"),
        ("7 减 2 等于几？只回答数字。", "5"),
        ("16 减 8 等于几？只回答数字。", "8"),
        ("What shape has four equal sides and four right angles?", "A square."),
    )
    return TRAIN + extra + tuple(arithmetic), validation


class ScaledInt4Linear(nn.Module):
    """Train the scale in the same INT4 representation used for inference."""

    def __init__(self, codes, scale, bias):
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)
        self.log_gain = nn.Parameter(torch.zeros_like(scale))

    def learned_scale(self):
        return self.scale * self.log_gain.clamp(-.25, .25).exp()

    def forward(self, x):
        weight = (self.codes * self.learned_scale()[:, None]).to(x.dtype)
        return F.linear(x, weight, self.bias)


def quantize_attention(model, last_layers=0, learned=None):
    from eval_native import fit_rows

    layers = model.get_decoder().layers
    trainable = {}
    used = set()
    for index, layer in enumerate(layers):
        kind = "linear_attn" if hasattr(layer, "linear_attn") else "self_attn"
        attention = getattr(layer, kind)
        for name, module in tuple(attention.named_children()):
            if not isinstance(module, nn.Linear) or min(module.weight.shape) < 128:
                continue
            key = f"layers.{index}.{kind}.{name}"
            codes, scale = fit_rows(module.weight.detach())
            bias = module.bias.detach() if module.bias is not None else None
            if learned is not None and key in learned:
                stored = learned[key].to(scale)
                if stored.shape != scale.shape:
                    raise ValueError(f"Wrong scale shape for {key}")
                scale = stored
                used.add(key)
            if index >= len(layers) - last_layers:
                projection = ScaledInt4Linear(codes, scale, bias)
                setattr(attention, name, projection)
                trainable[key] = projection
            else:
                weight = (codes * scale[:, None]).bfloat16()
                module.weight = nn.Parameter(weight, requires_grad=False)
    if learned is not None and used != set(learned):
        raise ValueError(f"Unrecognized scales: {sorted(set(learned)-used)}")
    return trainable


def examples(template, tokenizer, pairs):
    rows = []
    eos = tokenizer.token_to_id("<|im_end|>")
    for question, answer in pairs:
        prefix = prompt_ids(template, tokenizer, question)
        target = tokenizer.encode(answer, add_special_tokens=False).ids + [eos]
        rows.append((prefix + target[:-1], target))
    return rows


def response_logits(model, example, device):
    context, target = example
    ids = torch.tensor([context], device=device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(target)).logits[0].float()
    labels = torch.tensor(target, device=device)
    return logits, labels


def weighted_cross_entropy(logits, labels):
    values = F.cross_entropy(logits, labels, reduction="none")
    return (values.sum() + values[-1]) / (values.numel() + 1)


@torch.inference_mode()
def teacher_targets(model, data, device):
    cache = []
    for example in data:
        logits, _ = response_logits(model, example, device)
        top = logits.topk(48, dim=-1)
        cache.append((top.indices.cpu(), (top.values / 2.).softmax(-1).cpu()))
    return cache


@torch.no_grad()
def validation_loss(model, data, device):
    return sum(float(weighted_cross_entropy(*response_logits(model, x, device))) for x in data) / len(data)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--compressed", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--last-layers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=.003)
    parser.add_argument("--start-scales", type=Path)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.last_layers <= 24 or args.steps < 1:
        parser.error("Use 1–24 trainable layers and a positive number of steps")
    torch.set_num_threads(4)
    device = "cuda"
    template, tokenizer = template_and_tokenizer(args.source)
    training_pairs, validation_pairs = balanced_examples() if args.balanced else (TRAIN, VALIDATION)
    train = examples(template, tokenizer, training_pairs)
    validation = examples(template, tokenizer, validation_pairs)
    args.output.mkdir(parents=True, exist_ok=True)

    teacher = load_model(args.source, args.compressed, args.lab, device, "bf16")
    targets = teacher_targets(teacher, train, device)
    del teacher
    torch.cuda.empty_cache()

    student = load_model(args.source, args.compressed, args.lab, device, "qat_mlp")
    student.requires_grad_(False)
    learned = load_file(str(args.start_scales)) if args.start_scales else None
    projections = quantize_attention(student, args.last_layers, learned)
    params = [module.log_gain for module in projections.values()]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.)
    rng = random.Random(519)
    initial = best = validation_loss(student, validation, device)
    best_step = 0
    report = {"steps": args.steps, "train_examples": len(train), "validation_examples": len(validation),
              "projections": len(projections), "trainable_scales": sum(p.numel() for p in params),
              "last_layers": args.last_layers, "learning_rate": args.learning_rate,
              "balanced": args.balanced, "start_scales": str(args.start_scales) if args.start_scales else None,
              "initial_validation_ce": initial, "evaluations": []}
    output = args.output / "attention-scales.safetensors"
    started = time.monotonic()
    print("initial", round(initial, 4), "scales", report["trainable_scales"], flush=True)
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for index in rng.sample(range(len(train)), 2):
            logits, labels = response_logits(student, train[index], device)
            ce = weighted_cross_entropy(logits, labels)
            ids, probabilities = (x.to(device) for x in targets[index])
            relative = (logits.gather(-1, ids) / 2.).log_softmax(-1)
            kd = F.kl_div(relative, probabilities, reduction="batchmean") * 4.
            regularizer = torch.stack([p.square().mean() for p in params]).mean()
            ((.8 * ce + .2 * kd + .01 * regularizer) / 2.).backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.)
        if not torch.isfinite(grad):
            raise FloatingPointError("Non-finite scale gradients")
        optimizer.step()
        if step % 20 == 0 or step == args.steps:
            measured = validation_loss(student, validation, device)
            report["evaluations"].append({"step": step, "validation_ce": measured})
            print(step, "validation", round(measured, 4), "gradient", round(float(grad), 4),
                  "seconds", round(time.monotonic()-started, 1), flush=True)
            if measured < best or best_step == 0:
                best, best_step = measured, step
                with torch.no_grad():
                    scales = {key: value.learned_scale().cpu().contiguous() for key, value in projections.items()}
                temporary = output.with_suffix(".tmp")
                save_file(scales, str(temporary))
                temporary.replace(output)
            report.update({"selected_step": best_step, "selected_validation_ce": best,
                           "elapsed_seconds": round(time.monotonic()-started, 2)})
            write_report(args.output / "training.json", report)


if __name__ == "__main__":
    main()
