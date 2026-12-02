import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


DATA_DIR = Path(__file__).resolve().parent / 'data'

TRAIN_SIZE = 10000
epochs = 10
learning_rate = 1e-2
batch_size = 8

torch.set_float32_matmul_precision('high')

X_train_np = np.fromfile(DATA_DIR / "X_train.bin", dtype=np.float32).reshape(-1, 784)
y_train_np = np.fromfile(DATA_DIR / "y_train.bin", dtype=np.int32)
X_test_np = np.fromfile(DATA_DIR / "X_test.bin", dtype=np.float32).reshape(-1, 784)
y_test_np = np.fromfile(DATA_DIR / "y_test.bin", dtype=np.int32)

mean, std = 0.1307, 0.3081
X_train_np = (X_train_np - mean) / std
X_test_np = (X_test_np - mean) / std

train_data = torch.from_numpy(X_train_np[:TRAIN_SIZE].reshape(-1, 1, 28, 28)).to("cuda")
train_labels = torch.from_numpy(y_train_np[:TRAIN_SIZE]).long().to("cuda")
test_data = torch.from_numpy(X_test_np[:TRAIN_SIZE].reshape(-1, 1, 28, 28)).to("cuda")
test_labels = torch.from_numpy(y_test_np[:TRAIN_SIZE]).long().to("cuda")

class MLP(nn.Module):
    
    def __init__(self, in_features, hidden_features, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_features, num_classes)

    def forward(self, x):
        x = x.reshape(x.shape[0], 28 * 28)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
    
model = MLP(in_features=28*28, hidden_features=128, num_classes=10).to("cuda")

with torch.no_grad():
    fan_in = model.fc1.weight.size(1)
    scale = (6.0 / fan_in) ** 0.5
    model.fc1.weight.uniform_(-scale, scale)
    model.fc1.bias.zero_()
    
    fan_in = model.fc2.weight.size(1)
    scale = (6.0 / fan_in) ** 0.5
    model.fc2.weight.uniform_(-scale, scale)
    model.fc2.bias.zero_()

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=learning_rate)

def train_timed(model, criterion, optimizer, epoch, timing_stats, epoch_losses):
    model.train()
    epoch_loss = 0.0
    iters_per_epoch = math.ceil(train_data.shape[0] / batch_size)

    for i in range(iters_per_epoch):
        data_start = time.time()
        data = train_data[i * batch_size:(i+1) * batch_size]
        target = train_labels[i * batch_size:(i+1) * batch_size]
        data_end = time.time()
        timing_stats['data_loading'] += data_end - data_start
        optimizer.zero_grad()

        forward_start = time.time()
        output = model(data)
        loss = criterion(output, target)
        forward_end = time.time()
        timing_stats['forward'] += forward_end - forward_start

        backward_start = time.time()
        loss.backward()
        backward_end = time.time()
        timing_stats['backward'] += backward_end - backward_start

        update_start = time.time()
        optimizer.step()
        optimizer.zero_grad()
        update_end = time.time()
        timing_stats['weight_updates'] += update_end - update_start

        epoch_loss += loss.item()

    epoch_losses.append(epoch_loss / iters_per_epoch)


def evaluate(model, test_data, test_labels):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    total_batch_accuracy = torch.tensor(0.0, device=device)
    num_batches = 0
    with torch.no_grad():
        for i in range(math.ceil(len(test_data) / batch_size)):
            data = test_data[i * batch_size : (i + 1) * batch_size]
            target = test_labels[i * batch_size : (i + 1) * batch_size]
            
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)  # Get predicted class indices
            
            correct_batch = (predicted == target).sum().item()
            total_batch = target.size(0)
            if total_batch != 0:  
                batch_accuracy = correct_batch / total_batch
                total_batch_accuracy += batch_accuracy
                num_batches += 1

    avg_batch_accuracy = total_batch_accuracy / num_batches
    print(f"Average Batch Accuracy: {avg_batch_accuracy * 100:.2f}%")

if __name__ == "__main__":
    timing_stats = {'data_loading': 0.0, 'forward': 0.0, 'backward': 0.0, 'weight_updates': 0.0, 'total_time': 0.0}
    epoch_losses = []
    total_start = time.time()

    for epoch in range(epochs):
        train_timed(model, criterion, optimizer, epoch, timing_stats, epoch_losses)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_losses[-1]:.4f}")
    
    total_end = time.time()
    timing_stats['total_time'] = total_end - total_start

    print("\n=== PYTORCH IMPLEMENTATION TIMING BREAKDOWN ===")
    print(f"Total training time: {timing_stats['total_time']:.1f} seconds\n")

    print("Detailed Breakdown:")
    print(f"  Data loading:     {timing_stats['data_loading']:6.3f}s ({100.0 * timing_stats['data_loading'] / timing_stats['total_time']:5.1f}%)")
    print(f"  Forward pass:     {timing_stats['forward']:6.3f}s ({100.0 * timing_stats['forward'] / timing_stats['total_time']:5.1f}%)")
    print(f"  Backward pass:    {timing_stats['backward']:6.3f}s ({100.0 * timing_stats['backward'] / timing_stats['total_time']:5.1f}%)")
    print(f"  Weight updates:   {timing_stats['weight_updates']:6.3f}s ({100.0 * timing_stats['weight_updates'] / timing_stats['total_time']:5.1f}%)")

    print("Training completed!")

    evaluate(model, test_data, test_labels)