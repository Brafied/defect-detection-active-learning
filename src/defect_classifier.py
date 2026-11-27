import torch.nn as nn
from transformers import AutoModel

class DefectClassifier(nn.Module):
    def __init__(self, model_id):
        super().__init__()
        
        self.encoder = AutoModel.from_pretrained(model_id)
        self.classification_head = nn.Linear(self.encoder.config.hidden_sizes[-1], 1)

    def forward(self, pixel_values):
        features = self.encoder(pixel_values)
        logits = self.classification_head(features.pooler_output).squeeze(-1)
        
        return logits