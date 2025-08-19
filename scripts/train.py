import torch
from tqdm import trange
from utils.metrics import metrics
import logging
from datetime import datetime
import yaml
import random
from tqdm import tqdm

log_data = {"logs": []}

def log_message(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] {message}"
    log_data["logs"].append(log_entry)
    logging.info(message)
    with open("debug_log.txt", "a") as dbg:
        dbg.write(log_entry + "\n")

log_file = "config/logging_GPT.yaml"

def train(
    model,
    train_data,
    val_data,
    device,
    optimizer,
    epochs,
    save_epoch=1,
    patience=5,
):
    model = model.to(device)
    train_acc = metrics()
    loss_avg_train = metrics()
    val_acc = metrics()
    loss_avg_val = metrics()
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=0)
    best_val_loss = float('inf')
    epochs_no_improve = 0

    start = datetime.now()
    with trange(1, epochs + 1, desc="Training", unit="epoch") as epoch_bar:
        for epoch in epoch_bar:
            model.train()
            train_acc.reset()
            loss_avg_train.reset()

            total_train_batches = len(train_data) if hasattr(train_data, '__len__') else None
            train_bar = tqdm(
                train_data,
                total=total_train_batches,
                desc=f"Train Epoch {epoch}",
                leave=False,
                unit="batch"
            )
            for x in train_bar:
                x = x.to(device)
                optimizer.zero_grad()

                inputs = x[:, :-1]
                targets = x[:, 1:].reshape(-1)

                logits = model(inputs)
                logits = logits.reshape(-1, logits.size(-1))

                loss = loss_fn(logits, targets)
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    preds = logits.argmax(dim=-1)
                    mask = (targets != 0)
                    acc = (preds[mask] == targets[mask]).float().mean()

                batch_size = x.size(0)
                train_acc.step(acc.item(), batch_size)
                loss_avg_train.step(loss.item(), batch_size)

                train_bar.set_postfix({
                    'loss': f'{loss_avg_train.average:.4f}',
                    'acc':  f'{train_acc.average:.4f}'
                })
            train_bar.close()

            model.eval()
            val_acc.reset()
            loss_avg_val.reset()
            with torch.inference_mode():
                total_val_batches = len(val_data) if hasattr(val_data, '__len__') else None
                val_bar = tqdm(
                    val_data,
                    total=total_val_batches,
                    desc=f"Val Epoch {epoch}",
                    leave=False,
                    unit="batch"
                )
                for x in val_bar:
                    x = x.to(device)
                    inputs = x[:, :-1]
                    targets = x[:, 1:].reshape(-1)

                    logits = model(inputs).reshape(-1, logits.size(-1))
                    loss = loss_fn(logits, targets)
                    preds = logits.argmax(dim=-1)
                    mask = (targets != 0)
                    acc = (preds[mask] == targets[mask]).float().mean()

                    batch_size = x.size(0)
                    val_acc.step(acc.item(), batch_size)
                    loss_avg_val.step(loss.item(), batch_size)

                    val_bar.set_postfix({
                        'loss': f'{loss_avg_val.average:.4f}',
                        'acc':  f'{val_acc.average:.4f}'
                    })
                val_bar.close()

            epoch_bar.set_postfix({
                'train_loss': f'{loss_avg_train.average:.4f}',
                'train_acc':  f'{train_acc.average:.4f}',
                'val_loss':   f'{loss_avg_val.average:.4f}',
                'val_acc':    f'{val_acc.average:.4f}'
            })
            msg = (
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {loss_avg_train.average:.4f} | "
                f"Train Acc: {train_acc.average:.4f} | "
                f"Val Loss: {loss_avg_val.average:.4f} | "
                f"Val Acc: {val_acc.average:.4f}"
            )
            log_message(msg)
            with open(log_file, 'a') as f:
                yaml.dump({"logs": [log_data["logs"][-1]]}, f)

            if loss_avg_val.average < best_val_loss:
                best_val_loss = loss_avg_val.average
                epochs_no_improve = 0
                if epoch % save_epoch == 0:
                    torch.save(
                        model.state_dict(),
                        f'models/saved_models/model_epoch_{epoch}.pth'
                    )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    log_message("Early stopping triggered.")
                    break

    torch.save(model.state_dict(), 'models/saved_models/Final.pth')
    end = datetime.now()
    log_message(f'Training Time: {end - start}')
    with open(log_file, 'a') as f:
        yaml.dump({"logs": [log_data["logs"][-1]]}, f)

    return model, train_acc.hist, loss_avg_train.hist, val_acc.hist, loss_avg_val.hist
