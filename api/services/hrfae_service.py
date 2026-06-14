import sys
from pathlib import Path
import os
import torch
import yaml
from torchvision import transforms, utils
import numpy as np
from PIL import Image

# Add HRFAE to path so its internal imports (nets, datasets) work seamlessly
ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "HRFAE"))

from trainer import Trainer
from functions import clip_img


class HRFAEService:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        print("Initializing HRFAE Service...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        config_path = ROOT_DIR / "HRFAE" / "configs" / "001.yaml"
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.img_size = (self.config['input_w'], self.config['input_h'])
        self.trainer = Trainer(self.config)

        checkpoint_path = ROOT_DIR / "HRFAE" / "logs" / "001" / "checkpoint"
        self.trainer.load_checkpoint(str(checkpoint_path))
        self.trainer.to(self.device)
        self.trainer.eval()
        print(f"HRFAE Service loaded on {self.device}.")

    def preprocess(self, img_pil: Image.Image):
        """Preprocess a PIL image to match the original HRFAE test.py exactly."""
        resize = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor()
        ])
        normalize = transforms.Normalize(
            mean=[0.48501961, 0.45795686, 0.40760392], std=[1, 1, 1]
        )
        img = resize(img_pil)
        if img.size(0) == 1:   # handle grayscale
            img = torch.cat((img, img, img), dim=0)
        img = normalize(img)
        return img.unsqueeze(0).to(self.device)

    def process(self, input_path, output_path, source_age=25, target_age=65):
        """
        Age-progress a face image using HRFAE.

        Args:
            source_age: Current age of the subject (controls how much to transform).
            target_age: Desired output age (model range 20–70).
        """
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        original_pil = Image.open(input_path).convert("RGB")
        original_w, original_h = original_pil.size

        with torch.no_grad():
            image_A = self.preprocess(original_pil)
            age_a_tensor = torch.tensor([source_age]).to(self.device)
            image_A_modif = self.trainer.test_eval(
                image_A, age_a_tensor, target_age=target_age, hist_trans=True
            )
            tmp_path = output_path + ".tmp.png"
            utils.save_image(clip_img(image_A_modif), tmp_path)

        # Resize to match original aspect ratio
        result_pil = Image.open(tmp_path).convert("RGB")
        result_pil = result_pil.resize((original_w, original_h), Image.LANCZOS)
        os.remove(tmp_path)
        result_pil.save(output_path)


# Initialize on import so it's ready in memory
hrfae_service = HRFAEService.get_instance()
