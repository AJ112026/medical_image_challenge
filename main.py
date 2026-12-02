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


def run_training(args):
    """Build the training pipeline and save the best checkpoint."""
    # TODO:
    pass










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
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--num-workers", type=int, default=0)

  args = parser.parse_args()

  if args.mode == "train":
      run_training(args)
  else:
      run_prediction(args)
