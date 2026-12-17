import time
import torch
import torch.optim as optim


def train_adam(
    training_manager_instance,
    epochs,
    domains_data,
    dynamic_resampling=False,
    resample_fn=None,
    resample_interval=500,
    lr_begin=None,
    lr_finish=None,
):
    model = training_manager_instance.model
    model.train()

    if hasattr(model, "nu_networks"):
        for p in model.nu_networks.parameters():
            p.requires_grad_(False)

    if hasattr(model, "networks"):
        main_params = list(model.networks.parameters())
    elif hasattr(model, "network"):
        main_params = list(model.network.parameters())
    else:
        main_params = list(model.parameters())

    pinn = training_manager_instance.electro_magnetic_pinn
    t_cfg = getattr(pinn, "training_config", None)
    if_eval = getattr(pinn, "interface_loss_instance", None)

    base_lr = float(lr_begin) if lr_begin is not None else float(getattr(t_cfg, "adam_learning_rate", 1e-3))
    eta_min = float(lr_finish) if lr_finish is not None else float(getattr(t_cfg, "adam_eta_min", 1e-5))
    sched_type = str(getattr(t_cfg, "lr_scheduler_type", "exponential")).lower()
    max_clip_norm = float(getattr(t_cfg, "grad_clip_max_norm", 1.0))
    max_non_finite_streak = int(getattr(t_cfg, "max_non_finite_streak", 5))
    log_interval = int(getattr(t_cfg, "adam_log_interval", 100))
    alm_update_interval = int(getattr(t_cfg, "alm_update_interval", 500))

    for param_group in training_manager_instance.optimizer_adam.param_groups:
        param_group["initial_lr"] = base_lr
        param_group["lr"] = base_lr

    total_iters = max(int(epochs), 1)
    if sched_type == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            training_manager_instance.optimizer_adam, T_max=total_iters, eta_min=eta_min
        )
    else:
        gamma = (max(eta_min, 1e-12) / max(base_lr, 1e-12)) ** (1.0 / total_iters)
        scheduler = optim.lr_scheduler.ExponentialLR(training_manager_instance.optimizer_adam, gamma=gamma)

    non_finite_streak = 0
    stop_reason = f"completed all {epochs} epochs"

    for epoch in range(epochs):
        t0 = time.perf_counter()
        training_manager_instance.global_step += 1

        if dynamic_resampling and resample_fn and epoch > 0 and epoch % resample_interval == 0:
            domains_data = resample_fn()
            if if_eval is not None:
                if_eval.reset_multipliers()
            print(f"Adam epoch {epoch + 1:05d} | resampled collocation points")

        training_manager_instance.optimizer_adam.zero_grad(set_to_none=True)
        loss = training_manager_instance.compute_loss(domains_data)

        if not torch.isfinite(loss):
            non_finite_streak += 1
            print(f"Adam epoch {epoch + 1:05d} | warning: non-finite loss ({non_finite_streak}/{max_non_finite_streak})")
            if non_finite_streak >= max_non_finite_streak:
                stop_reason = f"stopped early due to non-finite loss ({max_non_finite_streak} consecutive steps)"
                break
            continue
        non_finite_streak = 0

        loss.backward()
        if max_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(main_params, max_norm=max_clip_norm)

        training_manager_instance.optimizer_adam.step()
        scheduler.step()

        if if_eval is not None and alm_update_interval > 0 and (epoch + 1) % alm_update_interval == 0:
            max_jump = if_eval.update_lagrange_multipliers(domains_data)
            print(f"Adam epoch {epoch + 1:05d} | ALM multiplier update | max |dAz*| = {max_jump:.3e}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        training_manager_instance.completed_adam_epochs = epoch + 1

        is_log = ((epoch + 1) == 1 or (epoch + 1) % log_interval == 0)
        is_vis = (
            training_manager_instance.visualizer is not None
            and (epoch + 1) % training_manager_instance.visualizer_update_interval == 0
        )

        if is_log or is_vis or training_manager_instance.visualizer is not None:
            bd = training_manager_instance.get_loss_breakdown()
            current_val = bd["total"]
        else:
            bd = None
            current_val = None

        if training_manager_instance.visualizer:
            training_manager_instance.visualizer.record_history(
                training_manager_instance.global_step, current_val, loss_breakdown=bd
            )

        if is_log:
            cur_lr = training_manager_instance.optimizer_adam.param_groups[0]["lr"]
            if if_eval is not None:
                print(
                    f"Adam epoch {epoch + 1:05d} | lr = {cur_lr:.2e} | total = {bd['total']:+.4e} | "
                    f"energy = {bd['variational_energy']:+.4e} | alm = {bd['interface_alm']:+.3e} | "
                    f"if_Az = {bd['interface_Az']:.2e} | bc = {bd['boundary_loss']:.2e} | time = {elapsed_ms:.2f} ms"
                )
            else:
                print(
                    f"Adam epoch {epoch + 1:05d} | lr = {cur_lr:.2e} | total = {bd['total']:+.4e} | "
                    f"energy = {bd['variational_energy']:+.4e} | coenergy = {bd['coenergy']:+.4e} | "
                    f"work = {bd['source_work']:+.4e} | bc = {bd['boundary_loss']:.2e} | time = {elapsed_ms:.2f} ms"
                )

        if is_vis:
            training_manager_instance.visualizer.save_frame(
                training_manager_instance.global_step,
                current_val,
                domains_data,
                loss_breakdown=bd,
            )

    print(f"Adam optimization finished ({stop_reason}).")
    return domains_data
