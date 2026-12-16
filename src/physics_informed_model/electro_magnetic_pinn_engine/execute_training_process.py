def execute_training_process(pinn_instance):
    if pinn_instance.pinn_architecture_instance is None:
        pinn_instance._build_system()

    def resample_data_fn():
        return pinn_instance.collocation_sampler_instance.generate_all_domain_points()

    domains_data = resample_data_fn()
    t_cfg = pinn_instance.training_config
    tm = pinn_instance.training_manager_instance

    total_adam_epochs = int(getattr(t_cfg, 'number_of_adam_epochs', 3000))
    lr_begin = float(getattr(t_cfg, 'adam_learning_rate', 1e-3))
    lr_finish = float(getattr(t_cfg, 'adam_eta_min', 1e-6))

    print(
        f"Variational Deep Ritz C0 direct nonlinear optimization "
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
        tm.train_lbfgs(domains_data=domains_data, max_iter=lbfgs_iters, lr=lbfgs_lr)

    if pinn_instance.visualizer_instance:
        pinn_instance.visualizer_instance.generate_animations()
