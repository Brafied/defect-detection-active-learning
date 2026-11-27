from torch.utils.data import Dataset
from PIL import Image
import torch

class VisaDatasetPartition(Dataset):
    def __init__(self, partition_path, processor):
        self.processor = processor
        
        self.examples = []
        for path in (partition_path / "good").glob("*"):
            self.examples.append((path, 0))
        for path in (partition_path / "bad").glob("*"):
            self.examples.append((path, 1))

    def __len__(self):
        length = len(self.examples)
        
        return length

    def __getitem__(self, index):
        path, label = self.examples[index]
        pixel_values = self.processor(Image.open(path))["pixel_values"][0]
        label = torch.tensor(label, dtype=torch.float32)
        
        return pixel_values, label, index