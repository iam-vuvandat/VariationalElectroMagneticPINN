import time
import torch
import torch.optim as optim


def _compute_network_grad_norm(parameters):
    sq_sum = None
    for param in parameters:
        if param.grad is not None:
            param_sq = torch.sum(param.grad.detach() ** 2)
            sq_sum = param_sq if sq_sum is None else (sq_sum + param_sq)
    if sq_sum is None:
        return 0.0
    return float(torch.sqrt(sq_sum).item())


def train_adam(
    training_manager_instance,
    epochs,
    domains_data,
    dynamic_resampling=False,
    resample_fn=None,
    resample_interval=200,
    lr_begin=None,
    lr_finish=None
):
    model = training_manager_instance.model
    model.train()

    pinn = training_manager_instance.electro_magnetic_pinn
    t_cfg = getattr(pinn, 'training_config', None)

    default_lr_begin = float(getattr(t_cfg, 'adam_learning_rate', training_manager_instance.base_learning_rate_adam))
    default_lr_finish = float(getattr(t_cfg, 'adam_eta_min', 1e-6))

    base_lr = float(lr_begin) if lr_begin is not None else default_lr_begin
    eta_min = float(lr_finish) if lr_finish is not None else default_lr_finish

    max_clip_norm = float(getattr(t_cfg, 'grad_clip_max_norm', 1.0))
    max_non_finite_streak = int(getattr(t_cfg, 'max_non_finite_streak', 5))
    log_interval = int(getattr(t_cfg, 'adam_log_interval', 100))
    energy_tol = getattr(t_cfg, 'energy_convergence_tol', None)
    energy_patience = int(getattr(t_cfg, 'energy_patience', 500))

    for param_group in training_manager_instance.optimizer_adam.param_groups:
        param_group['initial_lr'] = base_lr
        param_group['lr'] = base_lr

    total_iters = max(int(epochs), 1)
    sched_type = str(getattr(t_cfg, 'lr_scheduler_type', 'cosine')).lower()
    if sched_type == 'exponential' and base_lr > 0.0 and eta_min > 0.0:
        gamma = (eta_min / base_lr) ** (1.0 / float(total_iters))
        scheduler_adam = optim.lr_scheduler.ExponentialLR(
            training_manager_instance.optimizer_adam,
            gamma=gamma
        )
    else:
        scheduler_adam = optim.lr_scheduler.CosineAnnealingLR(
            training_manager_instance.optimizer_adam,
            T_max=total_iters,
            eta_min=eta_min
        )

    window_raw_grad_max = 0.0
    window_clip_hits = 0
    window_steps = 0

    stop_reason = f"completed all {epochs} epochs"
    non_finite_streak = 0
    stable_energy_steps = 0
    prev_energy_val = None
    training_manager_instance.completed_adam_epochs = 0

    for epoch in range(epochs):
        epoch_start_time = time.perf_counter()
        training_manager_instance.global_step += 1

        if dynamic_resampling and resample_fn and epoch > 0 and epoch % resample_interval == 0:
            domains_data = resample_fn()
            prev_energy_val = None
            stable_energy_steps = 0
            print(f"Adam epoch {epoch + 1:05d} | resampled quadrature points")

        training_manager_instance.optimizer_adam.zero_grad(set_to_none=True)
        loss = training_manager_instance.compute_loss(domains_data)

        if not torch.isfinite(loss):
            non_finite_streak += 1
            print(
                f"Adam epoch {epoch + 1:05d} | warning: non-finite loss detected "
                f"(streak {non_finite_streak}/{max_non_finite_streak})"
            )
            if non_finite_streak >= max_non_finite_streak:
                stop_reason = f"stopped early due to non-finite loss (NaN or Inf) for {max_non_finite_streak} consecutive steps"
                break
            continue
        non_finite_streak = 0

        loss.backward()

        window_steps += 1
        if max_clip_norm > 0.0:
            raw_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_clip_norm).item())
            if raw_norm > max_clip_norm:
                window_clip_hits += 1
        else:
            raw_norm = _compute_network_grad_norm(model.parameters())
        if raw_norm > window_raw_grad_max:
            window_raw_grad_max = raw_norm

        training_manager_instance.optimizer_adam.step()
        scheduler_adam.step()

        epoch_elapsed = time.perf_counter() - epoch_start_time
        training_manager_instance.completed_adam_epochs = epoch + 1

        is_log_step = ((epoch + 1) == 1 or (epoch + 1) % log_interval == 0)
        is_vis_frame_step = (
            training_manager_instance.visualizer is not None
            and (epoch + 1) % training_manager_instance.visualizer_update_interval == 0
        )
        need_breakdown = (
            is_log_step
            or is_vis_frame_step
            or training_manager_instance.visualizer is not None
            or energy_tol is not None
        )

        if need_breakdown:
            bd = training_manager_instance.get_loss_breakdown()
            current_loss_value = bd["total"]
        else:
            bd = None
            current_loss_value = loss.item()

        if training_manager_instance.visualizer:
            training_manager_instance.visualizer.record_history(
                training_manager_instance.global_step,
                current_loss_value,
                loss_breakdown=bd
            )

        converged_energy = False
        if energy_tol is not None and bd is not None:
            curr_energy = bd["variational_energy"]
            if prev_energy_val is not None:
                rel_change = abs(curr_energy - prev_energy_val) / max(abs(curr_energy), 1e-12)
                if rel_change < float(energy_tol):
                    stable_energy_steps += 1
                else:
                    stable_energy_steps = 0
                if stable_energy_steps >= energy_patience:
                    converged_energy = True
            prev_energy_val = curr_energy

        if is_log_step or converged_energy:
            if bd is None:
                bd = training_manager_instance.get_loss_breakdown()
                current_loss_value = bd["total"]
            bc_val = bd.get('boundary_loss', 0.0)
            current_lr = training_manager_instance.optimizer_adam.param_groups[0]['lr']
            denom_steps = max(window_steps, 1)
            clip_pct = 100.0 * window_clip_hits / denom_steps
            print(
                f"Adam epoch {epoch + 1:05d} | lr = {current_lr:.2e} | total = {current_loss_value:+.4e} | "
                f"energy = {bd.get('variational_energy', 0.0):+.4e} "
                f"(coenergy = {bd.get('magnetic_coenergy', 0.0):.3e}, work = {bd.get('source_work', 0.0):.3e}) | "
                f"boundary = {bc_val:.2e} | "
                f"grad_raw_max = {window_raw_grad_max:.2e}({clip_pct:.0f}%) | "
                f"time = {epoch_elapsed * 1000.0:.2f} ms"
            )
            window_raw_grad_max = 0.0
            window_clip_hits = 0
            window_steps = 0

        if training_manager_instance.visualizer and (is_vis_frame_step or converged_energy):
            if bd is None:
                bd = training_manager_instance.get_loss_breakdown()
                current_loss_value = bd["total"]
            training_manager_instance.visualizer.save_frame(
                training_manager_instance.global_step,
                current_loss_value,
                domains_data,
                loss_breakdown=bd
            )

        if converged_energy:
            stop_reason = (
                f"converged at epoch {epoch + 1}: relative variational energy change remained below "
                f"{float(energy_tol):.2e} for {energy_patience} consecutive steps"
            )
            break

    print(f"Adam optimization finished ({stop_reason}).")
    return domains_data
