from . import attention_maps, cls_probe, depth_probe, lost, seg_probe, token_norms, token_probe

# experiment.type -> run function. experiment.name (the results folder) can differ, e.g.
# seg_ade20k and seg_voc are both type seg_probe.
EXPERIMENTS = {
    "token_norms": token_norms.run,
    "attention_maps": attention_maps.run,
    "seg_probe": seg_probe.run,
    "depth_probe": depth_probe.run,
    "lost": lost.run,
    "cls_probe": cls_probe.run,
    "token_probe": token_probe.run,
}
