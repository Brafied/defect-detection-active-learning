import torch.nn as nn
from transformers import AutoModel

class DefectClassifier(nn.Module):
    def __init__(self, model_id, dropout_rate):
        super().__init__()
        
        self.encoder = AutoModel.from_pretrained(model_id)
        self.dropout = nn.Dropout(dropout_rate)
        self.classification_head = nn.Linear(self.encoder.config.hidden_sizes[-1], 1)

    def forward(self, pixel_values):
        features = self.encoder(pixel_values)
        masked_features = self.dropout(features.pooler_output)
        logits = self.classification_head(masked_features).squeeze(-1)

        return logits