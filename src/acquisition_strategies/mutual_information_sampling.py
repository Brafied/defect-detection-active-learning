from .base import AcquisitionStrategy
import torch

class MutualInformationSampling(AcquisitionStrategy):
    def __init__(self, monte_carlo_samples):
        self.monte_carlo_samples = monte_carlo_samples

    @staticmethod
    def calculate_entropy(probabilities):
        return -(probabilities * probabilities.log() + (1 - probabilities) * (1 - probabilities).log())

    def select(self, training_unlabeled_set_loader, queries, model):
        device = next(model.parameters()).device
        
        scores = []
        model.eval()
        model.dropout.train()
        with torch.no_grad():
            for pixel_values, _, _ in training_unlabeled_set_loader:
                pixel_values = pixel_values.to(device)

                sample_probabilities = []
                for _ in range(self.monte_carlo_samples):
                    logits = model(pixel_values)
                    probabilities = torch.sigmoid(logits)

                    sample_probabilities.append(probabilities)
                sample_probabilities = torch.stack(sample_probabilities)

                mutual_informations = self.calculate_entropy(sample_probabilities.mean(0)) - self.calculate_entropy(sample_probabilities).mean(0)

                scores.append(mutual_informations.cpu())
        scores = torch.cat(scores)

        unlabeled_set_indices = training_unlabeled_set_loader.dataset.indices
        selected_indices = [unlabeled_set_indices[index] for index in torch.topk(scores, queries).indices.tolist()]

        return selected_indices