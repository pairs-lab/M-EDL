import os
import torch
import numpy as np
import wandb

from utils.metrics import compute_X_Y_alpha, our_anomaly_detection


# -----------------------------------------------------------------------------
# Module-mode helpers
# -----------------------------------------------------------------------------
def _capture_module_modes(model):
    """Capture each module's training flag without assuming uniform submodule modes."""
    return [(module, module.training) for module in model.modules()]


def _restore_module_modes(module_modes):
    """Restore flags directly; calling train() recursively would destroy mixed modes."""
    for module, was_training in module_modes:
        module.training = was_training


def _keep_frozen_backbone_eval(model):
    """Keep a fully frozen `sequential` backbone in eval mode during router training."""
    backbone = getattr(model, 'sequential', None)
    if backbone is None:
        return
    params = list(backbone.parameters())
    if params and all(not p.requires_grad for p in params):
        backbone.eval()


def _get_loss_value(model, name):
    value = getattr(model, name, None)
    if value is None:
        value = getattr(model, f"{name}_", None)
    if value is None:
        return 0.0
    if torch.is_tensor(value):
        return value.item()
    return float(value)


def _to_cpu_tensor(x):
    if torch.is_tensor(x):
        return x.detach().cpu()
    return torch.as_tensor(np.asarray(x))


def compute_nll(Y, alpha, output_dim):
    """Mean NLL from the first output_dim Dirichlet parameters."""
    alpha = _to_cpu_tensor(alpha).double()[:, :output_dim]
    Y = _to_cpu_tensor(Y).long().view(-1)
    probs = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    p_true = probs[torch.arange(Y.numel()), Y].clamp_min(1e-12)
    return float(-torch.log(p_true).mean().item())


@torch.no_grad()
def compute_prediction_consistency(model, loader, num_classes, epoch, device):
    """Compare backbone-evidence, fused-alpha and hard predictions on every sample."""
    module_modes = _capture_module_modes(model)
    model.eval()

    total = 0
    correct_e = correct_a = correct_h = 0
    correct_returned_alpha = 0
    mismatch_ea = mismatch_eh = mismatch_ah = mismatch_any = 0
    returned_alpha_mismatch = 0
    max_offset_spread = 0.0
    geometric_fusion = getattr(model, 'fusion_mode', None) == 'geometric_lambda'

    try:
        for X, Y in loader:
            X = X.to(device)
            Y = Y.to(device).long().view(-1)

            evidence = model(X, return_output='evidence', compute_loss=False)
            alpha_output = model(
                X, return_output='alpha', compute_loss=False,
                epoch=epoch, max_epochs=1.0,
            )
            hard_output = model(
                X, Y, return_output='hard', compute_loss=True,
                epoch=epoch, max_epochs=1.0,
            )

            if not all(torch.is_tensor(v) for v in (evidence, alpha_output, hard_output)):
                raise TypeError("evidence, alpha and hard outputs must all be tensors")
            if evidence.ndim != 2 or evidence.shape[1] != num_classes:
                raise RuntimeError(
                    f"Evidence shape {tuple(evidence.shape)}; expected [N, {num_classes}]"
                )
            if alpha_output.ndim != 2 or alpha_output.shape[1] < num_classes:
                raise RuntimeError(
                    f"Alpha shape {tuple(alpha_output.shape)}; expected [N, >= {num_classes}]"
                )

            alpha = alpha_output[:, :num_classes]
            pred_e = evidence.argmax(dim=-1)
            pred_returned_alpha = alpha.argmax(dim=-1)
            # A shared additive lambda preserves class ordering mathematically.
            # At sufficiently small evidence scales, even float64 alpha values
            # can round distinct class scores to a tie.
            pred_a = pred_e if geometric_fusion else pred_returned_alpha
            pred_h = hard_output.reshape(-1).long()
            if not (len(Y) == len(pred_e) == len(pred_a) == len(pred_h)):
                raise RuntimeError("Batch-size mismatch among labels and model predictions")

            off = alpha - evidence
            spread = (off - off.mean(dim=1, keepdim=True)).abs().max().item()
            max_offset_spread = max(max_offset_spread, spread)

            correct_e += (pred_e == Y).sum().item()
            correct_a += (pred_a == Y).sum().item()
            correct_returned_alpha += (pred_returned_alpha == Y).sum().item()
            correct_h += (pred_h == Y).sum().item()
            mismatch_ea += (pred_e != pred_a).sum().item()
            returned_alpha_mismatch += (pred_e != pred_returned_alpha).sum().item()
            mismatch_eh += (pred_e != pred_h).sum().item()
            mismatch_ah += (pred_a != pred_h).sum().item()
            mismatch_any += ((pred_e != pred_a) | (pred_e != pred_h) | (pred_a != pred_h)).sum().item()
            total += Y.numel()
    finally:
        _restore_module_modes(module_modes)

    if total == 0:
        raise RuntimeError("Validation loader contains zero samples")

    result = {
        'total': total,
        'evidence_accuracy': correct_e / total,
        'alpha_accuracy': correct_a / total,
        'returned_alpha_accuracy': correct_returned_alpha / total,
        'hard_accuracy': correct_h / total,
        'evidence_alpha_mismatch': mismatch_ea,
        'returned_alpha_mismatch': returned_alpha_mismatch,
        'evidence_hard_mismatch': mismatch_eh,
        'alpha_hard_mismatch': mismatch_ah,
        'any_mismatch': mismatch_any,
        'max_classwise_offset_spread': max_offset_spread,
    }
    print("\n========== FULL VALIDATION PREDICTION CONSISTENCY ==========")
    print(f"Samples checked: {total}")
    print(f"Evidence accuracy: {100 * result['evidence_accuracy']:.4f}%")
    print(f"Mathematical alpha accuracy: {100 * result['alpha_accuracy']:.4f}%")
    if geometric_fusion:
        print(
            "Returned alpha accuracy (finite precision): "
            f"{100 * result['returned_alpha_accuracy']:.4f}%"
        )
    print(f"Hard accuracy:     {100 * result['hard_accuracy']:.4f}%")
    print(f"Evidence vs mathematical alpha mismatch: {mismatch_ea}/{total}")
    if geometric_fusion:
        print(f"Evidence vs returned alpha mismatch: {returned_alpha_mismatch}/{total}")
    print(f"Evidence vs Hard mismatch:  {mismatch_eh}/{total}")
    print(f"Alpha vs Hard mismatch:     {mismatch_ah}/{total}")
    print(f"Any prediction mismatch:    {mismatch_any}/{total}")
    print(f"Max class-wise (alpha-evidence) offset spread: {max_offset_spread:.12g}")
    print("============================================================\n")
    return result


def compute_val_selection_metrics(
    model, val_loader, val_ood_loaders, output_dim, max_epochs,
    full_config_dict, device, noise_epsilon=None,
):
    """Compute validation NLL and mean OOD AUPR for checkpoint selection."""
    loss_name = getattr(model, 'loss', full_config_dict.get('loss'))
    return_softmax = loss_name in ('MSE-softmax', 'CE-softmax')
    is_medl = full_config_dict.get('model_type') == 'medlnet'
    uncertainty_type = full_config_dict.get('val_ood_metric', 'vacuity')
    lamb1 = full_config_dict.get('lamb1')
    lamb2 = full_config_dict.get('lamb2')

    module_modes = _capture_module_modes(model)
    model.eval()
    result = {'nll': None, 'mean_ood_aupr': None, 'ood_aupr': {}}
    try:
        with torch.no_grad():
            if is_medl:
                id_Y, _, id_alpha, id_router = compute_X_Y_alpha(
                    model, val_loader, device, return_softmax=return_softmax,
                    epoch=max_epochs, max_epochs=max_epochs, return_router=True,
                )
                id_pi_reference = id_router['pi'].mean(dim=0)
            else:
                id_Y, _, id_alpha = compute_X_Y_alpha(
                    model, val_loader, device, return_softmax=return_softmax,
                    epoch=max_epochs, max_epochs=max_epochs,
                )
                id_router = None
                id_pi_reference = None

            result['nll'] = compute_nll(id_Y, id_alpha, output_dim)

            if val_ood_loaders and not return_softmax:
                ood_kwargs = {}
                if noise_epsilon is not None:
                    ood_kwargs['noise_epsilon'] = noise_epsilon
                for ood_name, ood_loader in val_ood_loaders.items():
                    if is_medl:
                        _, _, ood_alpha, ood_router = compute_X_Y_alpha(
                            model, ood_loader, device, return_softmax=False,
                            epoch=max_epochs, max_epochs=max_epochs,
                            return_router=True, **ood_kwargs,
                        )
                    else:
                        _, _, ood_alpha = compute_X_Y_alpha(
                            model, ood_loader, device, return_softmax=False,
                            epoch=max_epochs, max_epochs=max_epochs, **ood_kwargs,
                        )
                        ood_router = None
                    aupr, _, _, _ = our_anomaly_detection(
                        alpha=id_alpha, ood_alpha=ood_alpha,
                        uncertainty_type=uncertainty_type, save_path=None,
                        return_scores=True, router=id_router, ood_router=ood_router,
                        id_pi_reference=id_pi_reference, lamb1=lamb1, lamb2=lamb2,
                    )
                    result['ood_aupr'][ood_name] = float(aupr) * 100.0
                if result['ood_aupr']:
                    result['mean_ood_aupr'] = float(np.mean(list(result['ood_aupr'].values())))
    finally:
        _restore_module_modes(module_modes)
    return result


def _save_checkpoint(path, model, epoch, full_config_dict, val_loss, trackers):
    tmp_path = f"{path}.tmp"
    torch.save({
        'epoch': epoch,
        'model_config_dict': full_config_dict,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': model.optimizer.state_dict() if hasattr(model, 'optimizer') else None,
        'loss': val_loss,
        'best_val_acc': trackers['best_val_acc'],
        'best_nll': trackers['best_nll'],
        'best_mean_ood_aupr': trackers['best_mean_ood_aupr'],
    }, tmp_path)
    os.replace(tmp_path, path)


def compute_loss_accuracy(model, loader, epoch, device=torch.device('cpu'), is_fisher=False):
    """Compute sample-weighted loss and accuracy without changing module modes."""
    module_modes = _capture_module_modes(model)
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct = 0
    if is_fisher:
        loss_mse = loss_var = loss_kl = loss_fisher = 0.0

    try:
        with torch.no_grad():
            for X, Y in loader:
                X, Y = X.to(device), Y.to(device)
                if model.loss == 'DUQ':
                    Y_pred = model(X, Y, return_output='hard', compute_loss=False,
                                   epoch=epoch, max_epochs=1.0)
                else:
                    Y_pred = model(X, Y, return_output='hard', compute_loss=True,
                                   epoch=epoch, max_epochs=1.0)
                batch_size = X.size(0)
                if hasattr(model, 'grad_loss'):
                    total_loss += model.grad_loss.item() * batch_size
                total_samples += batch_size
                correct += (Y_pred.reshape(-1) == Y.reshape(-1)).sum().item()
                if is_fisher:
                    loss_mse += _get_loss_value(model, 'loss_mse') * batch_size
                    loss_var += _get_loss_value(model, 'loss_var') * batch_size
                    loss_kl += _get_loss_value(model, 'loss_kl') * batch_size
                    loss_fisher += _get_loss_value(model, 'loss_fisher') * batch_size
    finally:
        _restore_module_modes(module_modes)

    if total_samples == 0:
        raise RuntimeError("Validation/training loader contains zero samples.")
    total_loss /= total_samples
    accuracy = correct / total_samples
    if is_fisher:
        return (accuracy, total_loss, loss_mse / total_samples,
                loss_var / total_samples, loss_kl / total_samples,
                loss_fisher / total_samples)
    return accuracy, total_loss


@torch.no_grad()
def compute_hard_accuracy(model, loader, device, epoch, max_epochs):
    """Compute accuracy from the model's hard-prediction interface."""
    module_modes = _capture_module_modes(model)
    model.eval()
    total_samples = 0
    correct = 0
    try:
        for X, Y in loader:
            X = X.to(device)
            Y = Y.to(device).long().view(-1)
            prediction = model(
                X,
                return_output='hard',
                compute_loss=False,
                epoch=epoch,
                max_epochs=max_epochs,
            ).reshape(-1).long()
            if prediction.numel() != Y.numel():
                raise RuntimeError("Batch-size mismatch between predictions and labels")
            correct += (prediction == Y).sum().item()
            total_samples += Y.numel()
    finally:
        _restore_module_modes(module_modes)

    if total_samples == 0:
        raise RuntimeError("Evaluation loader contains zero samples")
    return correct / total_samples


def train(
    model, train_loader, val_loader, max_epochs=200, frequency=2, patience=5,
    model_path='saved_model', full_config_dict={}, use_wandb=False,
    device=torch.device('cpu'), is_fisher=False, output_dim=10, start_epoch=0,
    best_val_acc=0.0, best_nll=float('inf'),
    best_mean_ood_aupr=-float('inf'), val_ood_loaders=None, noise_epsilon=None,
):
    """Train model and save best-accuracy, best-NLL, best-OOD-AUPR and last checkpoints."""
    model.to(device)
    model.train()
    _keep_frozen_backbone_eval(model)
    frozen_geometric_accuracy = (
        getattr(model, 'complete_frozen', False)
        and getattr(model, 'fusion_mode', None) == 'geometric_lambda'
    )
    expected_val_accuracy = None

    val_losses = []
    val_accuracies = []
    best_val_loss = float('inf')
    val_loss = float('inf')
    track_ood = bool(val_ood_loaders)
    epoch = start_epoch - 1

    for epoch in range(start_epoch, max_epochs):
        epoch_pi = []
        epoch_lambda = []

        for X_train, Y_train in train_loader:
            X_train, Y_train = X_train.to(device), Y_train.to(device)
            model.train()
            _keep_frozen_backbone_eval(model)
            model(X_train, Y_train, compute_loss=True, epoch=epoch, max_epochs=max_epochs)
            if hasattr(model, 'pi_mean'):
                epoch_pi.append(model.pi_mean)
            if hasattr(model, 'lambda_fused_mean'):
                epoch_lambda.append(model.lambda_fused_mean)
            model.step()

        if full_config_dict.get('dataset_name') == 'MNIST' or full_config_dict.get('model_type') == 'DUQ':
            if hasattr(model, 'scheduler'):
                model.scheduler.step()

        is_final_epoch = epoch == max_epochs - 1
        if epoch % frequency == 0 or is_final_epoch:
            if use_wandb:
                train_metrics = compute_loss_accuracy(
                    model, train_loader, epoch, device=device, is_fisher=is_fisher,
                )
                if is_fisher:
                    train_accuracy, total_loss, loss_mse, loss_var, loss_kl, loss_fisher = train_metrics
                    wandb.log({
                        'Train/total_loss_': round(total_loss, 3),
                        'Train/loss_mse_': round(loss_mse, 3),
                        'Train/loss_var_': round(loss_var, 3),
                        'Train/loss_kl_': round(loss_kl, 3),
                        'Train/loss_fisher_': round(loss_fisher, 3),
                        'Train/Acc': round(train_accuracy * 100, 3),
                        'Train/epoch': epoch + 1,
                    })
                else:
                    train_accuracy, total_loss = train_metrics
                    wandb.log({'Train/total_loss_': round(total_loss, 3),
                               'Train/Acc': round(train_accuracy * 100, 3),
                               'Train/epoch': epoch + 1})

            val_accuracy, val_loss = compute_loss_accuracy(model, val_loader, epoch, device=device)
            if frozen_geometric_accuracy:
                if expected_val_accuracy is None:
                    expected_val_accuracy = val_accuracy
                elif val_accuracy != expected_val_accuracy:
                    raise RuntimeError(
                        "Validation hard accuracy changed during complete-frozen "
                        "geometric-lambda training "
                        f"({expected_val_accuracy:.6f} -> {val_accuracy:.6f} at "
                        f"epoch {epoch}). The frozen backbone or validation "
                        "inputs are changing."
                    )
            val_losses.append(val_loss)
            val_accuracies.append(val_accuracy)
            best_val_loss = min(best_val_loss, val_loss)

            sel = compute_val_selection_metrics(
                model, val_loader, val_ood_loaders if track_ood else None,
                output_dim=output_dim, max_epochs=max_epochs,
                full_config_dict=full_config_dict, device=device,
                noise_epsilon=noise_epsilon,
            )
            val_nll = sel['nll']
            val_mean_ood_aupr = sel['mean_ood_aupr']

            if use_wandb:
                log_dict = {
                    'Val/total_loss_': round(val_loss * 100, 3),
                    'Val/Acc': round(val_accuracy * 100, 3),
                    'Val/NLL': round(val_nll, 5),
                    'Val/epoch': epoch + 1,
                }
                if val_mean_ood_aupr is not None:
                    log_dict['Val/mean_OOD_AUPR'] = round(val_mean_ood_aupr, 3)
                    for name, value in sel['ood_aupr'].items():
                        log_dict[f'Val/OOD_AUPR_{name}'] = round(value, 3)
                wandb.log(log_dict)

            print(
                f"\033[34m Epoch {epoch} -> Val loss {val_loss * 100:.3f} | "
                f"Val Acc. {val_accuracy * 100:.3f}% | Best Val Acc. {best_val_acc * 100:.3f}% | "
                f"Val NLL {val_nll:.5f} | Best NLL {best_nll:.5f}\033[0m"
            )
            if val_mean_ood_aupr is not None:
                per_dataset = ', '.join(f'{k}: {v:.2f}' for k, v in sel['ood_aupr'].items())
                print(f"\033[34m Epoch {epoch} -> Val mean OOD AUPR {val_mean_ood_aupr:.3f}% "
                      f"(best {best_mean_ood_aupr:.3f}%) [{per_dataset}]\033[0m")

            if epoch_pi:
                avg_pi = torch.stack(epoch_pi).mean(dim=0).detach().cpu().numpy()
                print(f"\033[36m Epoch {epoch} -> Avg Weights: {np.round(avg_pi, 4)}\033[0m")
            if epoch_lambda:
                avg_lambda = torch.stack(epoch_lambda).mean(dim=0).detach().cpu().numpy()
                print(f"\033[36m Epoch {epoch} -> Avg Fused Lambda: {np.round(avg_lambda, 4)}\033[0m")

            improved_acc = val_accuracy > best_val_acc
            improved_nll = not np.isnan(val_nll) and val_nll < best_nll
            improved_ood = (val_mean_ood_aupr is not None and
                            not np.isnan(val_mean_ood_aupr) and
                            val_mean_ood_aupr > best_mean_ood_aupr)
            if improved_acc:
                best_val_acc = val_accuracy
            if improved_nll:
                best_nll = val_nll
            if improved_ood:
                best_mean_ood_aupr = val_mean_ood_aupr

            trackers = {'best_val_acc': best_val_acc, 'best_nll': best_nll,
                        'best_mean_ood_aupr': best_mean_ood_aupr}
            if improved_acc:
                _save_checkpoint(f'{model_path}_best', model, epoch, full_config_dict, val_loss, trackers)
                print(f"Best-acc model saved, Epoch: {epoch}, Val Acc: {best_val_acc * 100:.3f}%")
            if improved_nll:
                _save_checkpoint(f'{model_path}_best_nll', model, epoch, full_config_dict, val_loss, trackers)
                print(f"Best-NLL model saved, Epoch: {epoch}, Val NLL: {best_nll:.5f}")
            if improved_ood:
                _save_checkpoint(f'{model_path}_best_ood_aupr', model, epoch, full_config_dict, val_loss, trackers)
                print(f"Best-OOD-AUPR model saved, Epoch: {epoch}, Val mean OOD AUPR: {best_mean_ood_aupr:.3f}%")
            _save_checkpoint(f'{model_path}_last', model, epoch, full_config_dict, val_loss, trackers)

            if np.isnan(val_loss):
                print('Detected NaN Loss')
                break

    trackers = {'best_val_acc': best_val_acc, 'best_nll': best_nll,
                'best_mean_ood_aupr': best_mean_ood_aupr}
    _save_checkpoint(f'{model_path}_last', model, epoch, full_config_dict, val_loss, trackers)
    print(f'Last model saved, Epoch: {epoch}')
    return trackers
