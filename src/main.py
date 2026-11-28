from acquisition_strategies.random_sampling import RandomSampling
from acquisition_strategies.entropy_sampling import EntropySampling
from acquisition_strategies.mutual_information_sampling import MutualInformationSampling
import torch
import argparse
from pathlib import Path
from transformers import AutoImageProcessor
from visa_dataset_partition import VisaDatasetPartition
from torch.utils.data import DataLoader
from defect_classifier import DefectClassifier
from torch.utils.data import Subset
from train_model import train_model
from evaluate_model import evaluate_model

SPLITS = ["1cls", "2cls_highshot", "2cls_fewshot"]
OBJECTS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
ACQUISITION_STRATEGIES = {
    "random": RandomSampling,
    "entropy": EntropySampling,
    "mutual_information": MutualInformationSampling
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def parse_arguments():
    argument_parser = argparse.ArgumentParser()

    argument_parser.add_argument("--model_id", required=True, type=str)
    argument_parser.add_argument("--data_path", required=True, type=str)
    argument_parser.add_argument("--split", required=True, choices=SPLITS)
    argument_parser.add_argument("--object", required=True, choices=OBJECTS)
    argument_parser.add_argument("--acquisition_strategy", required=True, choices=ACQUISITION_STRATEGIES.keys())
    argument_parser.add_argument("--initial_labeled_set_size", required=True, type=int)
    argument_parser.add_argument("--rounds", required=True, type=int)
    argument_parser.add_argument("--queries_per_round", required=True, type=int)
    argument_parser.add_argument("--epochs_per_round", required=True, type=int)
    argument_parser.add_argument("--batch_size", required=True, type=int)
    argument_parser.add_argument("--learning_rate", required=True, type=float)
    argument_parser.add_argument("--dropout_rate", required=True, type=float)
    argument_parser.add_argument("--monte_carlo_samples", required=False, type=int)

    arguments = argument_parser.parse_args()
    
    if arguments.acquisition_strategy == "mutual_information" and arguments.monte_carlo_samples is None:
        argument_parser.error("--monte_carlo_samples is required when acquisition strategy is mutual_information")

    return arguments

def load_data(arguments):
    root_path = Path(arguments.data_path) / arguments.split / arguments.object
    processor = AutoImageProcessor.from_pretrained(arguments.model_id)

    training_partition = VisaDatasetPartition(root_path / "train", processor)
    initial_labeled_set_indices = torch.randperm(len(training_partition))[:arguments.initial_labeled_set_size].tolist()

    testing_partition = VisaDatasetPartition(root_path / "test", processor)
    testing_loader = DataLoader(testing_partition, arguments.batch_size, False)
    
    return training_partition, initial_labeled_set_indices, testing_loader

def construct_model(arguments):
    model = DefectClassifier(arguments.model_id, arguments.dropout_rate).to(DEVICE)
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False
        
    return model

def run_active_learning(arguments, training_partition, initial_labeled_set_indices, testing_loader):
    labeled_set_indices = set(initial_labeled_set_indices)
    unlabeled_set_indices = set(range(len(training_partition))) - labeled_set_indices
    
    metrics = []
    for current_round in range(arguments.rounds):
        model = construct_model(arguments)
        training_labeled_set_loader = DataLoader(Subset(training_partition, sorted(labeled_set_indices)), arguments.batch_size, True)

        train_model(arguments, model, training_labeled_set_loader)
        
        current_round_metrics = evaluate_model(model, testing_loader)
        
        metrics.append({
            "round": current_round + 1,
            "labeled_set_size": len(labeled_set_indices),
            "unlabeled_set_size": len(unlabeled_set_indices),
            "fpr": current_round_metrics["fpr"],
            "tpr": current_round_metrics["tpr"],
            "thresholds": current_round_metrics["thresholds"],
            "roc_auc": current_round_metrics["roc_auc"]
        })
        
        print(f"Round: {current_round + 1} | labeled set size: {len(labeled_set_indices)} | unlabeled set size: {len(unlabeled_set_indices)}")
        print(f"Fpr: {current_round_metrics['fpr']}")
        print(f"Tpr: {current_round_metrics['tpr']}")
        print(f"Thresholds: {current_round_metrics['thresholds']}")
        print(f"Roc auc: {current_round_metrics['roc_auc']}")

        if not unlabeled_set_indices:
            break

        if arguments.acquisition_strategy == "mutual_information":
            acquisition_strategy = ACQUISITION_STRATEGIES[arguments.acquisition_strategy](arguments.monte_carlo_samples)
        else:
            acquisition_strategy = ACQUISITION_STRATEGIES[arguments.acquisition_strategy]()
        training_unlabeled_set_loader = DataLoader(Subset(training_partition, sorted(unlabeled_set_indices)), arguments.batch_size, False)
        queries = min(arguments.queries_per_round, len(unlabeled_set_indices))
        selected_indices = acquisition_strategy.select(training_unlabeled_set_loader, queries, model)

        labeled_set_indices.update(selected_indices)
        unlabeled_set_indices.difference_update(selected_indices)

    return metrics

def main():
    arguments = parse_arguments()
    
    training_partition, initial_labeled_set_indices, testing_loader = load_data(arguments)
    
    run_active_learning(arguments, training_partition, initial_labeled_set_indices, testing_loader)
    
if __name__ == "__main__":
    main()