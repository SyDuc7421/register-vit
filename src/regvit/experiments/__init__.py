from . import attention_maps, cls_probe, lost, seg_probe, token_norms

EXPERIMENTS = {
    "token_norms": token_norms.run,
    "attention_maps": attention_maps.run,
    "seg_probe": seg_probe.run,
    "lost": lost.run,
    "cls_probe": cls_probe.run,
}
