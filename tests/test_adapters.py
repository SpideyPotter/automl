import json

import pytest
import yaml

from automl.datasets.adapters import available_formats, prepare
from automl.datasets.validate import DatasetError


def test_yolo_adapter(dataset_factory):
    root = dataset_factory()
    result = prepare(root)
    assert result.root == root.resolve()
    assert result.stats["adapter"]["source_format"] == "yolo"
    assert available_formats() == ("yolo", "coco", "voc", "hf-parquet")


def coco(root, *, bad_box=False):
    for split in ("train", "val"):
        directory = root / split
        directory.mkdir(parents=True)
        (directory / "a.jpg").write_bytes(b"image")
        doc = {
            "categories": [{"id": 7, "name": "leaf"}],
            "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 80}],
            "annotations": [
                {"image_id": 1, "category_id": 7, "bbox": [10, 20, 200 if bad_box else 20, 40]}
            ],
        }
        (directory / "_annotations.coco.json").write_text(json.dumps(doc))


def test_coco_conversion(tmp_path):
    root = tmp_path / "source"
    coco(root)
    result = prepare(root)
    assert result.class_names == ["leaf"]
    assert (result.root / "labels/train/0.txt").read_text().strip() == "0 0.2 0.5 0.2 0.5"
    assert result.stats["splits"]["val"]["labelled"] == 1
    assert (root / "train/_annotations.coco.json").exists()
    assert prepare(root).stats == result.stats
    cfg = yaml.safe_load(result.data_yaml.read_text())
    assert cfg["train"] == "images/train"


def test_bad_conversion_is_not_published(tmp_path):
    root = tmp_path / "bad"
    coco(root, bad_box=True)
    with pytest.raises(DatasetError, match="outside image"):
        prepare(root)
    assert not (tmp_path / "bad.yolo").exists()


def test_voc_conversion(tmp_path):
    root = tmp_path / "voc"
    for split in ("train", "val"):
        base = root / split
        (base / "Annotations").mkdir(parents=True)
        (base / "JPEGImages").mkdir()
        (base / "JPEGImages/a.jpg").write_bytes(b"image")
        (base / "Annotations/a.xml").write_text("""<annotation><filename>a.jpg</filename>
<size><width>100</width><height>80</height></size><object><name>leaf</name>
<bndbox><xmin>1</xmin><ymin>1</ymin><xmax>100</xmax><ymax>80</ymax></bndbox>
</object></annotation>""")
    result = prepare(root)
    assert result.class_names == ["leaf"]
    assert (result.root / "labels/train/0.txt").read_text().strip() == "0 0.5 0.5 1 1"


def test_unknown_format(tmp_path):
    with pytest.raises(DatasetError, match="unknown dataset format"):
        prepare(tmp_path, "unknown")
