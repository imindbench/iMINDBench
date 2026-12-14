def test_required_public_dataset_classes_are_exported():
    from imindbench import datasets

    for name in (
        "Neuroprobe2025",
        "NeuroprobeV2",
        "KelesBYD2024",
        "BerezutskayaPippi2022",
    ):
        assert getattr(datasets, name).__name__ == name


def test_exact_public_pipeline_ids_and_assets_are_packaged():
    from importlib.resources import files

    root = files("imindbench.pipeline")
    for pipeline_id in ("neuroprobe_2025", "keles_byd_2024", "berezutskaya_pippi_2022"):
        assert root.joinpath(pipeline_id, "pipeline.py").is_file()
    assert root.joinpath("pippi_subset_tiers.py").is_file()
    for pipeline_id in ("keles_byd_2024", "berezutskaya_pippi_2022"):
        pipeline = root.joinpath(pipeline_id)
        assert (
            len(
                [
                    item
                    for item in pipeline.joinpath("labels").iterdir()
                    if item.name.endswith(".csv")
                ]
            )
            == 30
        )
        assert pipeline.joinpath("brain_areas", "brain_area_labels.csv").is_file()
