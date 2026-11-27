from abc import ABC, abstractmethod

class AcquisitionStrategy(ABC):
    @abstractmethod
    def select(self, training_unlabeled_set_loader, queries, model):
        raise NotImplementedError