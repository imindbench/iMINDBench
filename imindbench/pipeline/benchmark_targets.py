"""Default (subject, session) pairs shared by preparation and grid evaluation."""

BENCHMARK_TARGETS = {
    "berezutskayapippi2022": ((1, 1), (9, 2), (21, 1), (23, 1), (42, 1)),
    "kelesbyd2024": (
        (41, 1),
        (41, 2),
        (42, 1),
        (42, 2),
        (43, 1),
        (43, 2),
        (44, 1),
        (47, 1),
        (47, 2),
        (48, 1),
        (48, 2),
        (49, 1),
        (49, 2),
        (51, 1),
        (51, 2),
        (53, 1),
        (53, 2),
        (54, 1),
        (54, 2),
        (55, 1),
        (55, 2),
        (56, 1),
        (56, 2),
        (57, 1),
        (57, 2),
        (58, 1),
        (60, 1),
        (62, 1),
        (62, 2),
    ),
    "neuroprobev2": ((1, 1), (3, 0), (4, 0), (10, 0), (7, 0)),
}


def benchmark_manifest(manifest, provider, *, full):
    """Restrict discovered recordings before Brainsets dispatches downloads."""
    if full:
        return manifest
    targets = BENCHMARK_TARGETS[provider]
    if provider == "kelesbyd2024":
        ids = [f"sub-CS{s}_ses-P{s}CSR{t}" for s, t in targets]
        keep = manifest.index.isin(ids)
    elif provider == "neuroprobev2":
        keep = [
            (row.subject_id, row.trial_id) in targets for row in manifest.itertuples()
        ]
    else:
        keep = [
            (row.test_subject, row.test_run) in targets for row in manifest.itertuples()
        ]
    selected = manifest.loc[keep]
    if selected.empty:
        raise ValueError(
            f"No benchmark recordings found for {provider}. Use --full to include other recordings."
        )
    return selected
