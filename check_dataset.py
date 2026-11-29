"""Smoke test for dataset.py on the fake data (run `python make_fake_data.py` first)."""
from torch.utils.data import DataLoader

from dataset import ISICDataset, build_transforms, read_metadata, split_metadata

DATA = "data"

# 1. Metadata inlezen en splitsen per patiënt
meta = read_metadata(f"{DATA}/train-metadata.csv", training=True)
train_meta, val_meta = split_metadata(meta)
print(f"train: {len(train_meta)} rijen ({train_meta.target.sum()} kwaadaardig) | "
      f"val: {len(val_meta)} rijen ({val_meta.target.sum()} kwaadaardig)")

# 2. Datasets maken: augmentatie alleen voor train
train_ds = ISICDataset(train_meta, f"{DATA}/train-image.hdf5", build_transforms(224, training=True))
val_ds = ISICDataset(val_meta, f"{DATA}/train-image.hdf5", build_transforms(224, training=False))

# 3. Eén voorbeeld bekijken
item = train_ds[0]
print("één item:", item["isic_id"], tuple(item["image"].shape), item["image"].dtype, item["target"])

# 4. Een batch via de DataLoader (zoals in de training)
batch = next(iter(DataLoader(train_ds, batch_size=8, shuffle=True)))
print("batch:", tuple(batch["image"].shape), tuple(batch["target"].shape), len(batch["isic_id"]), "ids")

# 5. Testset (zonder target)
test_meta = read_metadata(f"{DATA}/test-metadata.csv", training=False)
test_ds = ISICDataset(test_meta, f"{DATA}/test-image.hdf5", build_transforms(224, training=False), training=False)
test_item = test_ds[0]
print("test-item:", test_item["isic_id"], tuple(test_item["image"].shape), "target aanwezig:", "target" in test_item)
print("OK: dataset.py werkt van begin tot einde")
