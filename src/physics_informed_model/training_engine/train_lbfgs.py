import time
import torch
import torch.optim as optim


def train_lbfgs(training_manager_instance, domains_data, max_iter=300, lr=1.0):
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

    optimizer_lbfgs = optim.LBFGS(
        main_params,
        lr=float(lr),
        max_iter=int(max_iter),
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    step_counter = [0]
    start_time = time.perf_counter()

    def closure():
        optimizer_lbfgs.zero_grad(set_to_none=True)
        loss = training_manager_instance.compute_loss(domains_data)
        if torch.isfinite(loss):
            loss.backward()
        step_counter[0] += 1
        training_manager_instance.global_step += 1
        if step_counter[0] == 1 or step_counter[0] % 50 == 0:
            bd = training_manager_instance.get_loss_breakdown()
            print(
                f"L-BFGS eval {step_counter[0]:04d} | total = {bd['total']:+.4e} | "
                f"energy = {bd['variational_energy']:+.4e} | boundary = {bd['boundary_loss']:.2e}"
            )
        return loss

    optimizer_lbfgs.step(closure)
    elapsed = time.perf_counter() - start_time
    bd = training_manager_instance.get_loss_breakdown()
    print(
        f"L-BFGS refinement finished ({step_counter[0]} evaluations, {elapsed:.2f} s) | "
        f"final energy = {bd['variational_energy']:+.4e} | boundary = {bd['boundary_loss']:.2e}."
    )
    return domains_data
