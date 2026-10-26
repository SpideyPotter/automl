from __future__ import annotations

import shutil

import pytest

from automl.datasets.validate import DatasetError, validate


def test_docs_layout(dataset_factory):
    root = dataset_factory(layout="images_split")
    r = validate(root)
    assert r.class_names == ["leaf", "stem"]
    assert r.stats["splits"]["train"]["images"] == 12
    assert r.stats["splits"]["val"]["images"] == 4
    assert r.stats["splits"]["train"]["missing_labels"] == 0
    assert r.stats["total_boxes"] > 0


def test_roboflow_layout(dataset_factory):
    root = dataset_factory(layout="split_images", name="rf")
    r = validate(root)
    assert r.stats["splits"]["train"]["labelled"] == 12


def test_missing_data_yaml_is_recovered(dataset_factory):
    """A zip without data.yaml should still work if the layout is conventional."""
    root = dataset_factory(write_yaml=False, name="noyaml")
    r = validate(root)
    assert r.class_names, "layout was conventional, so a data.yaml should be synthesized"
    assert r.stats["splits"]["val"]["images"] == 4


def test_nested_data_yaml(dataset_factory, tmp_path):
    """Archives commonly add a wrapper dir; the shallowest data.yaml wins."""
    inner = dataset_factory(name="inner")
    outer = tmp_path / "outer"
    outer.mkdir()
    shutil.move(str(inner), str(outer / "release"))
    r = validate(outer)
    assert r.class_names == ["leaf", "stem"]


def test_no_val_split_is_rejected(dataset_factory):
    root = dataset_factory()
    shutil.rmtree(root / "images" / "val")
    (root / "labels" / "val").exists() and shutil.rmtree(root / "labels" / "val")
    with pytest.raises(DatasetError, match="val image directory"):
        validate(root)


def test_nc_mismatch_warns(dataset_factory):
    root = dataset_factory()
    p = root / "data.yaml"
    p.write_text(p.read_text().replace("nc: 2", "nc: 5"))
    r = validate(root)
    assert any("disagrees" in w for w in r.warnings)


def test_imbalance_and_box_sizes(dataset_factory):
    root = dataset_factory(imbalance=True, name="imb")
    r = validate(root)
    assert "box_size_share" in r.stats
    shares = r.stats["box_size_share"]
    assert abs(sum(shares.values()) - 1.0) < 1e-6


def test_missing_labels_counted(dataset_factory):
    root = dataset_factory(name="nolabels")
    for f in (root / "labels" / "train").glob("*.txt"):
        f.unlink()
    r = validate(root)
    assert r.stats["splits"]["train"]["missing_labels"] == 12
    assert any("no label files" in w for w in r.warnings)


def test_synthesizes_missing_data_yaml(dataset_factory):
    """coco8 and many Kaggle exports ship images/ and labels/ but no data.yaml."""
    root = dataset_factory(write_yaml=False, name="synth", layout="images_split")
    r = validate(root)
    assert (root / "data.yaml").exists()
    assert any("generated one" in w for w in r.warnings)
    assert r.stats["splits"]["train"]["images"] == 12


def test_synthesized_nc_uses_max_class_id_not_distinct_count(dataset_factory):
    """YOLO class ids are absolute indices: nc must be max_id + 1, or every
    label above the gap is silently remapped."""
    root = dataset_factory(write_yaml=False, name="sparse", layout="images_split")
    lbl = next((root / "labels" / "train").glob("*.txt"))
    lbl.write_text("75 0.5 0.5 0.2 0.2\n")
    r = validate(root)
    assert len(r.class_names) == 76, f"expected nc=76, got {len(r.class_names)}"


def test_unrecognisable_layout_is_rejected(tmp_path):
    root = tmp_path / "junk"
    (root / "random").mkdir(parents=True)
    (root / "random" / "a.txt").write_text("hi")
    with pytest.raises(DatasetError, match="could not infer the layout"):
        validate(root)


def test_roboflow_layout_with_parent_relative_paths(dataset_factory):
    """Roboflow writes 'val: ../valid/images' and a directory called valid/.

    Resolved literally, '../valid/images' lands outside the dataset. That broke
    validation, and would also have broken training inside the pod.
    """
    root = dataset_factory(layout="roboflow", name="rf2")
    r = validate(root)
    assert r.stats["splits"]["train"]["images"] == 12
    assert r.stats["splits"]["val"]["images"] == 4


def test_data_yaml_is_normalised_to_portable_form(dataset_factory):
    """After validation the yaml must work from both the host and the pod."""
    import yaml as _yaml

    root = dataset_factory(layout="roboflow", name="rf3")
    validate(root)
    cfg = _yaml.safe_load((root / "data.yaml").read_text())
    assert cfg["path"] == "."
    assert cfg["val"] == "valid/images", "split must be relative to the dataset root"
    assert not str(cfg["train"]).startswith(".."), "'..' would escape the mount in the pod"


def test_validation_split_aliases(dataset_factory, tmp_path):
    """'validation/' should be found the same way 'valid/' is."""
    root = dataset_factory(layout="split_images", name="alias")
    (root / "val").rename(root / "validation")
    (root / "data.yaml").unlink()
    r = validate(root)
    assert r.stats["splits"]["val"]["images"] == 4


def test_split_outside_the_dataset_is_refused(dataset_factory, tmp_path):
    """An absolute path to someone else's directory is unreachable in the pod,
    so it must not be silently accepted."""
    outside = tmp_path / "elsewhere" / "images"
    outside.mkdir(parents=True)
    (outside / "x.png").write_bytes(b"\x89PNG")
    root = dataset_factory(name="escape")
    p = root / "data.yaml"
    p.write_text(p.read_text().replace("val: images/val", "val: ../elsewhere/images"))
    r = validate(root)
    # Falls back to the real val dir inside the dataset rather than the escape.
    assert str(r.stats["splits"]["val"]["dir"]).startswith(str(root))


def test_class_name_order_survives_normalisation(dataset_factory):
    """Roboflow emits names in lexicographic order ('0','10','2'); that IS the
    index mapping, so reordering them would mislabel every box.

    Uses the roboflow layout so the yaml is actually rewritten - an already
    portable yaml is deliberately left alone.
    """
    import yaml as _yaml

    root = dataset_factory(layout="roboflow", name="order")
    p = root / "data.yaml"
    p.write_text("train: ../train/images\nval: ../valid/images\nnc: 3\nnames:\n- '0'\n- '10'\n- '2'\n")
    r = validate(root)
    assert r.class_names == ["0", "10", "2"]
    assert _yaml.safe_load(p.read_text())["names"] == {0: "0", 1: "10", 2: "2"}


def test_a_portable_data_yaml_is_left_untouched(dataset_factory):
    """Don't rewrite what is already correct."""
    root = dataset_factory(name="untouched")
    before = (root / "data.yaml").read_text()
    validate(root)
    assert (root / "data.yaml").read_text() == before


def test_missing_validation_does_not_silently_use_test(dataset_factory):
    root = dataset_factory(layout="roboflow")
    (root / "valid").rename(root / "test")
    with pytest.raises(DatasetError, match="test split is not used automatically") as error:
        validate(root)
    assert "../valid/images" in str(error.value)
    assert "Found splits: train, test" in str(error.value)
    assert not (root / "valid").exists()
