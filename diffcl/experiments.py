"""Experiment identifiers shared by the CLI, matrix planner and model."""

MASKED_BLOCK = {"no_signed": 2, "no_absolute": 3, "no_product": 4, "no_local": 5}
VARIANTS = (
    "full", "cnn", "no_cl1", "no_cl2", "no_cl", "simple_diff",
    "no_local", "fixed_gate", "no_pairwise", "no_signed", "no_absolute",
    "no_product", "simple_diff_matched",
)


def variant_config(config, variant):
    """Record the same effective objective weights used by the trainer."""
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant: {variant}')
    cfg = {**config, 'variant': variant}
    if variant in ('no_cl1', 'no_cl'):
        cfg['cl1_weight'] = 0.0
    if variant in ('no_cl2', 'no_cl'):
        cfg['cl2_weight'] = 0.0
    if variant == 'no_cl':
        cfg['use_contrastive'] = False
    if variant == 'no_pairwise':
        cfg['pairwise_weight'] = 0.0
    return cfg
