"""只调整本次转写的乐器分类分数，保留原有音高、时值、力度与声部特征。"""

from .instrumentation import DRUMS


def guide_muscriptor(model, instruments, choice):
    """按实际词表选取组首音色，不把多选名单当成必须出现的乐器提示。"""
    if choice.mode == "auto":
        return instruments, None

    from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES

    tokenizer = model._tokenizer
    allowed = choice.programs
    groups = tokenizer.group_program_map
    selected = {
        name: groups[gid][0]
        for name, gid in MT3_FULL_PLUS_GROUP_NAMES.items()
        if name != "drums" and gid in groups and allowed.intersection(groups[gid])
        and (not instruments or name in instruments)
    }
    drums = DRUMS in allowed and (not instruments or "drums" in instruments)
    if not choice.allow_others:
        names = list(selected) + (["drums"] if drums else [])
        # 没有交集时保留原分轨供合谱复核，避免把整轨硬解为另一种乐器。
        return names or instruments, None

    ids = [
        i for i, event in enumerate(tokenizer._vocab)
        if (event.type == "program" and event.value in selected.values())
        or (event.type == "drum" and drums)
    ]
    if not ids:
        return instruments, None
    layer = model._model.linear
    bias = layer.weight.new_zeros(layer.out_features)
    bias[ids] = 0.5

    def prefer(_layer, _args, scores):
        return scores + bias.to(scores.dtype)

    return instruments, layer.register_forward_hook(prefer)


def guide_dettato(grouper, choice):
    """新建的分组器单独持有逐音、整轨两个分类头。两处同步加权，避免后续命名抵消偏好。"""
    if choice.mode == "auto":
        return
    import torch
    from dettato.grouper.instruments import INSTRUMENTS, PROGRAMS

    programs = choice.programs
    indices = [i for i, name in enumerate(INSTRUMENTS) if programs.intersection(PROGRAMS[name])]
    if not indices:
        return
    # 强约束仍保留声学反证，防止把组合外所有音符都塞给唯一一件乐器。
    delta = 0.5 if choice.allow_others else 2.0
    with torch.no_grad():
        grouper.model.heads.inst.bias[indices] += delta
    grouper.th[-1][1][indices] += delta
