from torch import nn
import torch

def train_model(arguments, model, training_labeled_set_loader):
    device = next(model.parameters()).device
    
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(filter(lambda parameter: parameter.requires_grad, model.parameters()), arguments.learning_rate)
    for current_epoch in range(arguments.epochs_per_round):
        cumulative_loss = 0.0
        model.train()
        for pixel_values, label, _ in training_labeled_set_loader:
            pixel_values = pixel_values.to(device)
            labels = label.to(device)

            optimizer.zero_grad()
            logits = model(pixel_values)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()

            cumulative_loss += loss.item() * labels.size(0)

        print(f"Epoch: {current_epoch + 1} | training loss: {cumulative_loss / len(training_labeled_set_loader.dataset):.4f}")