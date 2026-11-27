from .base import AcquisitionStrategy
import torch

class EntropySampling(AcquisitionStrategy):
    def select(self, training_unlabeled_set_loader, queries, model):
        device = next(model.parameters()).device

        scores = []
        model.eval()
        with torch.no_grad():
            for pixel_values, _, _ in training_unlabeled_set_loader:
                pixel_values = pixel_values.to(device)

                logits = model(pixel_values)
                probabilities = torch.sigmoid(logits)
                entropies = -(probabilities * probabilities.log() + (1 - probabilities) * (1 - probabilities).log())

                scores.append(entropies.cpu())
        scores = torch.cat(scores)
        
        unlabeled_set_indices = training_unlabeled_set_loader.dataset.indices
        selected_indices = [unlabeled_set_indices[index] for index in torch.topk(scores, queries).indices.tolist()]

        return selected_indices