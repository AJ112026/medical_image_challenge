import argparse
from pathlib import Path
from dataset import (
    ISICDataset,
    build_transforms,
    read_metadata,
    split_metadata,
)
from model import SkinLesionClassifier
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from dataset import read_metadata, build_transforms, ISICDataset
from model import SkinLesionClassifier, predict
from metrics import partial_auc
from calibration import apply_calibrator, load_calibrator



def make_train_loader(train, args, epoch):
    pos = train[train["target"] == 1]
    negatives = train[train["target"] == 0]
    neg = negatives.sample(n=min(args.neg_ratio * len(pos), len(negatives)), random_state=args.seed + epoch)    #na x aantal rondes zal je alle negatieve in rekening hebbe, gebracht, dit is een epoch
    subset = pd.concat([pos, neg])
    dataset = ISICDataset(
        subset,
        Path(args.data_dir) / "train-image.hdf5",
        build_transforms(args.image_size, training=True),
        training=True,
    )
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)


def run_training(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)

    meta = read_metadata(data_dir / "train-metadata.csv", training=True)
    train, val = split_metadata(meta, seed=args.seed)

    val_dataset = ISICDataset(
        val,
        data_dir / "train-image.hdf5",
        build_transforms(args.image_size, training=False),
        training=True,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = SkinLesionClassifier(pretrained=True).to(device)

    pos_weight = torch.tensor([args.pos_weight], device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_pauc = -1.0
    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        loader = make_train_loader(train, args, epoch)
        model.train()
        total_loss = 0.0

        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(targets)

        train_loss = total_loss / len(loader.dataset)
        _, val_probs = predict(model, val_loader, device, use_tta=False)
        val_pauc = partial_auc(val["target"].to_numpy(), val_probs)
        print(f"epoch {epoch + 1}/{args.epochs} | train loss {train_loss:.4f} | val pAUC {val_pauc:.4f}")

        if val_pauc > best_pauc:
            best_pauc = val_pauc
            torch.save(model.state_dict(), checkpoint)
            print("  -> beste model bewaard")

    print(f"klaar, beste val pAUC {best_pauc:.4f}")






def run_prediction(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)

    meta = read_metadata(data_dir / "test-metadata.csv", training=False)                   # 1
    dataset = ISICDataset(
        meta,
        data_dir / "test-image.hdf5",
        build_transforms(args.image_size, training=False),
        training=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = SkinLesionClassifier()                  # 3
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)

    ids, probs = predict(model, loader, device, use_tta=True)            # 4
    if args.calibration is not None:
        probs = apply_calibrator(probs, load_calibrator(args.calibration))
        print(f"kansen gecalibreerd met {args.calibration}")

    out = Path(args.output_dir)    # 5
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"isic_id": ids, "target": probs}).to_csv(out / "submission.csv", index=False)
    print(f"submission.csv geschreven: {len(ids)} rijen")












if __name__ == "__main__":

  parser = argparse.ArgumentParser(description="ISIC 2024 student lab")

  parser.add_argument(
      "--mode", choices=("train", "predict"), default="train"
  )
  parser.add_argument("--data-dir", type=Path, default=Path("data"))
  parser.add_argument(
      "--checkpoint", type=Path, default=Path("outputs/model.pt")
  )
  parser.add_argument(
      "--output-dir", type=Path, default=Path("outputs")
  )
  parser.add_argument("--epochs", type=int, default=5)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--image-size", type=int, default=224)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--num-workers", type=int, default=0)
  parser.add_argument("--lr", type=float, default=1e-4)
  parser.add_argument("--neg-ratio", type=int, default=20)
  parser.add_argument("--pos-weight", type=float, default=5.0)
  parser.add_argument("--calibration", type=Path, default=None)

  args = parser.parse_args()


  if args.mode == "train":
      run_training(args)
  else:
      run_prediction(args)
