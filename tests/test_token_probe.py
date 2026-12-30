import torch

from regvit.experiments.token_probe import holdout_split, pick_tokens


def test_pick_tokens_draws_from_the_right_group():
    is_out = torch.tensor([[0, 1, 0, 1], [1, 0, 0, 0]], dtype=torch.bool)
    seen = set()
    for s in range(30):
        out, normal, ok = pick_tokens(is_out, torch.Generator().manual_seed(s))
        assert ok.all()
        assert is_out[torch.arange(2), out].all() and not is_out[torch.arange(2), normal].any()
        seen.add(int(out[0]))
    assert seen == {1, 3}  # random among the outliers, not always the first


def test_pick_tokens_flags_images_missing_a_group():
    is_out = torch.tensor([[0, 0, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.bool)
    assert pick_tokens(is_out, torch.Generator().manual_seed(0))[2].tolist() == [False, False, True]


def test_holdout_split_is_disjoint_and_covers_every_class():
    y = torch.arange(5).repeat_interleave(10)
    fit, held = holdout_split(y, 0.2, torch.Generator().manual_seed(0))
    assert sorted(torch.cat([fit, held]).tolist()) == list(range(50))
    assert torch.bincount(y[held]).tolist() == [2] * 5


def test_report_lists_table1_next_to_paper():
    from regvit.report.build import table1
    res = {"token_probe_aircraft": {"dinov2_vitl14": {
        "top1_cls": 0.8, "top1_normal": 0.2, "top1_outlier": 0.7, "kept_test_frac": 0.9,
        "details": {k: {"std": 0.01} for k in ("cls", "normal", "outlier")}}}}
    md = "\n".join(table1(res, None))
    assert "| aircraft | 87.3 / 17.1 / 79.1 | 80.0 ± 1.0 / 20.0 ± 1.0 / 70.0 ± 1.0 | 90% |" in md
    assert table1({}, None) == []
