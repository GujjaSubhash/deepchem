"""
Testing singletask/multitask dataset merging
"""
import os
import deepchem as dc
import numpy as np
import pytest


def test_merge():
    """Test that datasets can be merged."""
    current_dir = os.path.dirname(os.path.realpath(__file__))

    dataset_file = os.path.join(current_dir,
                                "../../models/tests/assets/example.csv")

    featurizer = dc.feat.CircularFingerprint(size=1024)
    tasks = ["log-solubility"]
    loader = dc.data.CSVLoader(tasks=tasks,
                               feature_field="smiles",
                               featurizer=featurizer)
    first_dataset = loader.create_dataset(dataset_file)
    first_dataset.reshard(10)
    second_dataset = loader.create_dataset(dataset_file)

    merged_dataset = dc.data.DiskDataset.merge([first_dataset, second_dataset])

    assert len(merged_dataset) == len(first_dataset) + len(second_dataset)
    assert merged_dataset.get_shard_size() == 10

    # Test merging of numpy datasets
    X1, y1 = np.random.rand(5, 3), np.random.randn(5, 1)
    first_dataset = dc.data.NumpyDataset(X1, y1)
    X2, y2 = np.random.rand(5, 3), np.random.randn(5, 1)
    second_dataset = dc.data.NumpyDataset(X2, y2)
    merged_dataset = dc.data.NumpyDataset.merge([first_dataset, second_dataset])
    assert len(merged_dataset) == len(first_dataset) + len(second_dataset)


def test_merge_numpy_folds(tmp_path):
    """Task names and label shapes survive merging and reopening folds."""
    X = np.arange(12).reshape(6, 2)
    y = np.column_stack((X[:, 0], X[:, 1]**2))
    folds = [dc.data.NumpyDataset(X[i:i + 3], y[i:i + 3]) for i in (0, 3)]

    dc.data.DiskDataset.merge(folds, merge_dir=str(tmp_path))
    merged = dc.data.DiskDataset(str(tmp_path))

    np.testing.assert_array_equal(merged.get_task_names(), [0, 1])
    np.testing.assert_array_equal(merged.y, y)
    assert merged.get_shape()[1] == y.shape


def test_merge_incompatible_numpy_tasks(tmp_path):
    """A single-task fold cannot be merged with a two-task fold."""
    X = np.ones((3, 2))
    folds = [dc.data.NumpyDataset(X, X[:, 0]), dc.data.NumpyDataset(X, X)]
    with pytest.raises(ValueError, match="different task specifications"):
        dc.data.DiskDataset.merge(folds, merge_dir=str(tmp_path))


def test_subset():
    """Tests that subsetting of datasets works."""
    current_dir = os.path.dirname(os.path.realpath(__file__))

    dataset_file = os.path.join(current_dir,
                                "../../models/tests/assets/example.csv")

    featurizer = dc.feat.CircularFingerprint(size=1024)
    tasks = ["log-solubility"]
    loader = dc.data.CSVLoader(tasks=tasks,
                               feature_field="smiles",
                               featurizer=featurizer)
    dataset = loader.create_dataset(dataset_file, shard_size=2)

    shard_nums = [1, 2]

    orig_ids = dataset.ids
    _, _, _, ids_1 = dataset.get_shard(1)
    _, _, _, ids_2 = dataset.get_shard(2)

    subset = dataset.subset(shard_nums)
    after_ids = dataset.ids

    assert len(subset) == 4
    assert sorted(subset.ids) == sorted(np.concatenate([ids_1, ids_2]))
    assert list(orig_ids) == list(after_ids)
