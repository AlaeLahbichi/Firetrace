from pathlib import Path

from firetrace import PROJECT_ROOT, load_config


def test_config_loads():
    cfg = load_config()
    assert cfg["data"]["tile_size"] > 0
    assert set(cfg["targets"]) >= {"segmentation_iou", "area_abs_error_pct"}


def test_paths_are_absolute_and_exist():
    cfg = load_config()
    for key in ("raw", "interim", "processed", "reference", "outputs"):
        p = Path(cfg["paths"][key])
        assert p.is_absolute() and p.is_relative_to(PROJECT_ROOT)
        assert p.exists(), f"dossier manquant : {p}"
