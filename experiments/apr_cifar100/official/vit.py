"""CIFAR Vision Transformer shared by the linear and APR cosine classifiers."""

from torchvision.models.vision_transformer import VisionTransformer


def make_vit(num_classes: int = 100) -> VisionTransformer:
    """Build a randomly initialized ViT with torchvision's linear classifier."""
    return VisionTransformer(
        image_size=32,
        patch_size=4,
        num_layers=6,
        num_heads=6,
        hidden_dim=384,
        mlp_dim=1536,
        dropout=0.0,
        attention_dropout=0.0,
        num_classes=num_classes,
    )
