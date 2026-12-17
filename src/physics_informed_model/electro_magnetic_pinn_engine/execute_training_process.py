from training_engine.pretrain_nu_networks import pretrain_nu_networks
from training_engine.fit_nu_network_step import fit_nu_network_step
from training_engine.fpi_convergence_tracker import FPIConvergenceTracker


def execute_training_process(pinn_instance):
    if pinn_instance.pinn_architecture_instance is None:
        pinn_instance._build_system()

    def resample_data_fn():
        return pinn_instance.collocation_sampler_instance.generate_all_domain_points()

    domains_data = resample_data_fn()
    t_cfg = pinn_instance.training_config
    tm = pinn_instance.training_manager_instance
    arch = pinn_instance.pinn_architecture_instance

    total_adam_epochs = int(getattr(t_cfg, 'number_of_adam_epochs', 3000))
    lr_begin = float(getattr(t_cfg, 'adam_learning_rate', 1e-3))
    lr_finish = float(getattr(t_cfg, 'adam_eta_min', 1e-6))

    has_nonlinear_nets = hasattr(arch, 'nu_networks') and len(arch.nu_networks) > 0
    if has_nonlinear_nets:
        for p in arch.nu_networks.parameters():
            p.requires_grad_(False)
        pretrain_nu_networks(pinn_instance, domains_data)

    enable_fpi = bool(getattr(t_cfg, 'enable_nonlinear_adaptation_stage', True)) and has_nonlinear_nets

    if enable_fpi:
        if bool(getattr(t_cfg, 'enable_fpi_l2_evaluation', True)):
            pinn_instance.fpi_tracker_instance = FPIConvergenceTracker(pinn_instance)
        else:
            pinn_instance.fpi_tracker_instance = None

        fpi_outer_iters = max(int(getattr(t_cfg, 'fpi_outer_iterations', 10)), 1)
        enable_warmup = bool(getattr(t_cfg, 'enable_linear_warmup_stage', True))
        warmup_ratio = float(getattr(t_cfg, 'linear_warmup_epochs_ratio', 0.3)) if enable_warmup else 0.0

        epochs_warmup = int(round(total_adam_epochs * warmup_ratio))
        remaining_epochs = max(total_adam_epochs - epochs_warmup, fpi_outer_iters)
        epochs_per_fpi = max(remaining_epochs // fpi_outer_iters, 1)

        if epochs_warmup > 0:
            print(f"Stage 1A: Linear warm-up stage ({epochs_warmup} Adam epochs).")
            domains_data = tm.train_adam(
                epochs=epochs_warmup,
                domains_data=domains_data,
                dynamic_resampling=pinn_instance.sampler_config.dynamic_resampling,
                resample_fn=resample_data_fn,
                resample_interval=pinn_instance.sampler_config.resample_interval,
                lr_begin=lr_begin,
                lr_finish=lr_finish
            )

        fpi_lr_begin = float(getattr(t_cfg, 'fpi_lr_begin', 3e-4))
        fpi_lr_finish = float(getattr(t_cfg, 'fpi_lr_finish', 1e-5))
        tracker = pinn_instance.fpi_tracker_instance

        for f_iter in range(fpi_outer_iters):
            pinn_instance.current_fpi_step = f_iter
            if tracker is not None:
                tracker.snapshot_before_fpi_step()

            fit_metrics = fit_nu_network_step(pinn_instance, domains_data, f_iter=f_iter)

            if tracker is not None:
                eval_rec = tracker.evaluate_after_fpi_step(f_iter=f_iter, fit_metrics=fit_metrics)
                print(
                    f"Stage 1B [FPI {f_iter + 1}/{fpi_outer_iters}] | alpha = {fit_metrics['alpha']:.2f} | "
                    f"FPI_rel_L2(mu_r) = {eval_rec['fpi_rel_l2_mu']:.3e} | "
                    f"FPI_rel_L2(nu*) = {eval_rec['fpi_rel_l2_nu']:.3e} | "
                    f"net_fit_L2(nu*) = {eval_rec['net_rel_l2_nu']:.3e}"
                )
                if eval_rec["converged"]:
                    print(
                        f"FPI early stopping triggered at iteration {f_iter + 1}: "
                        f"{eval_rec['metric_name']} = {eval_rec['metric_val']:.3e} < {t_cfg.fpi_tolerance:.3e}."
                    )
                    break
            else:
                print(
                    f"Stage 1B [FPI {f_iter + 1}/{fpi_outer_iters}] | alpha = {fit_metrics['alpha']:.2f} | "
                    f"max_nu_diff = {fit_metrics['max_nu_diff']:.3e} | "
                    f"net_fit_L2(nu*) = {fit_metrics['max_net_rel_l2_nu']:.3e}"
                )

            domains_data = tm.train_adam(
                epochs=epochs_per_fpi,
                domains_data=domains_data,
                dynamic_resampling=pinn_instance.sampler_config.dynamic_resampling,
                resample_fn=resample_data_fn,
                resample_interval=pinn_instance.sampler_config.resample_interval,
                lr_begin=fpi_lr_begin,
                lr_finish=fpi_lr_finish
            )

        if getattr(t_cfg, 'enable_lbfgs_refinement', False):
            lbfgs_iters = int(getattr(t_cfg, 'lbfgs_max_iter', 300))
            lbfgs_lr = float(getattr(t_cfg, 'lbfgs_lr', 1.0))
            print(f"Stage 2: L-BFGS variational refinement ({lbfgs_iters} max iterations, lr = {lbfgs_lr}).")
            domains_data = tm.train_lbfgs(domains_data=domains_data, max_iter=lbfgs_iters, lr=lbfgs_lr)

            post_lbfgs_step = int(getattr(pinn_instance, 'current_fpi_step', 0)) + 1
            pinn_instance.current_fpi_step = post_lbfgs_step
            if tracker is not None:
                tracker.snapshot_before_fpi_step()
            fit_metrics = fit_nu_network_step(pinn_instance, domains_data, f_iter=post_lbfgs_step)
            if tracker is not None:
                eval_rec = tracker.evaluate_after_fpi_step(f_iter=post_lbfgs_step, fit_metrics=fit_metrics)
                print(
                    f"Stage 2 [Post-LBFGS nu sync] | alpha = {fit_metrics['alpha']:.2f} | "
                    f"FPI_rel_L2(mu_r) = {eval_rec['fpi_rel_l2_mu']:.3e} | "
                    f"FPI_rel_L2(nu*) = {eval_rec['fpi_rel_l2_nu']:.3e} | "
                    f"net_fit_L2(nu*) = {eval_rec['net_rel_l2_nu']:.3e}"
                )
            else:
                print(
                    f"Stage 2 [Post-LBFGS nu sync] | alpha = {fit_metrics['alpha']:.2f} | "
                    f"max_nu_diff = {fit_metrics['max_nu_diff']:.3e} | "
                    f"net_fit_L2(nu*) = {fit_metrics['max_net_rel_l2_nu']:.3e}"
                )

        if tracker is not None:
            tracker.evaluate_against_bh_reference()
    else:
        print(
            f"Variational Deep Ritz C0 optimization "
            f"({total_adam_epochs} Adam epochs, learning rate: {lr_begin} to {lr_finish})."
        )
        domains_data = tm.train_adam(
            epochs=total_adam_epochs,
            domains_data=domains_data,
            dynamic_resampling=pinn_instance.sampler_config.dynamic_resampling,
            resample_fn=resample_data_fn,
            resample_interval=pinn_instance.sampler_config.resample_interval,
            lr_begin=lr_begin,
            lr_finish=lr_finish
        )

        if getattr(t_cfg, 'enable_lbfgs_refinement', False):
            lbfgs_iters = int(getattr(t_cfg, 'lbfgs_max_iter', 300))
            lbfgs_lr = float(getattr(t_cfg, 'lbfgs_lr', 1.0))
            print(f"Stage 2: L-BFGS variational refinement ({lbfgs_iters} max iterations, lr = {lbfgs_lr}).")
            domains_data = tm.train_lbfgs(domains_data=domains_data, max_iter=lbfgs_iters, lr=lbfgs_lr)

    if pinn_instance.visualizer_instance:
        pinn_instance.visualizer_instance.generate_animations()
