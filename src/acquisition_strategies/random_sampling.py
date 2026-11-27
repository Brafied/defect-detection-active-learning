from .base import AcquisitionStrategy
import torch

class RandomSampling(AcquisitionStrategy):
    def select(self, training_unlabeled_set_loader, queries, model):
        unlabeled_set_indices = training_unlabeled_set_loader.dataset.indices
        selected_indices = [unlabeled_set_indices[index] for index in torch.randperm(len(unlabeled_set_indices))[:queries].tolist()]

        return selected_indices