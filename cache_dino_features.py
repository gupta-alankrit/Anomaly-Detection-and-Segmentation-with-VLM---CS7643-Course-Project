"""Cache DINOv2-L/14 features with the shared feature-cache writer."""
from cache_clip_features import main as cache_features


if __name__ == "__main__":
    cache_features(fixed_embedding="dino")
