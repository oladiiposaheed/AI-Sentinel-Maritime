from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass
class Config:
    '''Simple hackathon settings for training, evaluation, and paths.'''

    epochs: int = 5
    batch_size: int = 4
    learning_rate: float = 0.005
    num_classes: int = 7  # 0 is background + 6 ship classes
    conf_threshold: float = 0.5
    seed: int = 42
    pretrained: bool = False
    class_names: Tuple[str, ...] = (
        'background',
        'cargo_ship',
        'tanker',
        'fishing_vessel',
        'sailboat',
        'buoy',
        'container_ship',
    )

    @property
    def root_dir(self) -> Path:
        '''Return project root folder.'''
        # Go up two levels from src/config.py
        return Path(__file__).resolve().parent.parent

    @property
    def train_img_dir(self) -> Path:
        '''Return training images folder.'''
        # Point to processed training images
        return self.root_dir / 'data' / 'processed' / 'images' / 'train'

    @property
    def train_label_dir(self) -> Path:
        '''Return training labels folder.'''
        # Point to processed training YOLO labels
        return self.root_dir / 'data' / 'processed' / 'labels' / 'train'

    @property
    def val_img_dir(self) -> Path:
        '''Return validation images folder.'''
        # Point to processed validation images
        return self.root_dir / 'data' / 'processed' / 'images' / 'val'

    @property
    def val_label_dir(self) -> Path:
        '''Return validation labels folder.'''
        # Point to processed validation YOLO labels
        return self.root_dir / 'data' / 'processed' / 'labels' / 'val'

    @property
    def models_dir(self) -> Path:
        '''Return saved weights folder.'''
        # Point to saved model checkpoints directory
        return self.root_dir / 'models'

    @property
    def outputs_dir(self) -> Path:
        '''Return evaluation outputs folder.'''
        # Point to evaluation and prediction outputs directory
        return self.root_dir / 'outputs'

    def validate_paths(self, require_train: bool = False) -> None:
        '''Ensure output directories exist and check required data folders.'''
        # Create models and outputs folders if missing
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        if require_train:
            for folder in (
                self.train_img_dir,
                self.train_label_dir,
                self.val_img_dir,
                self.val_label_dir,
            ):
                if not folder.exists():
                    raise FileNotFoundError(f'Missing folder: {folder}')


AppSettings = Config


def get_settings() -> AppSettings:
    '''Return a fresh settings object.'''
    # Return a clean Config instance for callers
    return AppSettings()