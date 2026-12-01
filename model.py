import timm
import torch
from torch import nn


class SkinLesionClassifier(nn.Module):
    def __init__(self, model_name="tf_efficientnetv2_s.in21k_ft_in1k", pretrained=False, 
                 dropout=0.2, freeze_backbone=False):
        super().__init__()

        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.head = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(self.backbone.num_features, 1),)

        if freeze_backbone:
            self.set_backbone_trainable(False)

    def set_backbone_trainable(self, trainable):
        """Freeze (False) or unfreeze (True) the weights of the backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = trainable


    def forward(self, images):
        """Return raw logits.

        Args:
            images: float tensor with shape [B, 3, H, W].

        Returns:
            Float tensor with shape [B], including when B equals 1.
        """

        features = self.backbone(images)
        logits = self.head(features)
        return logits.squeeze(-1)


def predict(model, loader, device, use_tta=False):
    """Generate predictions.

    Returns:
        A tuple (isic_ids, probabilities) containing aligned lists.
        Each probability must be a finite number in [0, 1].
    """
    model.to(device)  # model en afbeelding op zelfde rekenapparaat
    model.eval()  # zet model in testmodus

    isic_ids = []
    probabilities = []

    dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    use_amp = dev_type == "cuda"

    with torch.no_grad(), torch.autocast(device_type=dev_type, enabled=use_amp):
        for batch in loader:
            images = batch["image"].to(device)

            if use_tta:
                views = [
                    images,
                    torch.flip(images, dims=[3]),
                    torch.flip(images, dims=[2]),
                    torch.flip(images, dims=[2, 3]),
                ]
                # Plak 4 tensors van shape [B, 3, H, W] aan elkaar tot [4*B, 3, H, W]
                batch_views = torch.cat(views, dim=0)

                # 1 forward pass in plaats van 4
                logits = model(batch_views)

                # Zet om naar kansen in float32, reshape naar [4, B] en neem het gemiddelde
                probs = torch.sigmoid(logits.float()).view(len(views), -1).mean(dim=0)
            else:
                logits = model(images)
                probs = torch.sigmoid(logits.float())  # zet logits naar kans tss 0 en 1

            isic_ids.extend(batch["isic_id"])  # zet de isic_ids van de batch in de lijst
            probabilities.extend(probs.cpu().tolist())

    return isic_ids, probabilities