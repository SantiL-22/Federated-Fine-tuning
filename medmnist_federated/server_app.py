"""medmnist_federated: ServerApp for federated ResNet-18 on OrganAMNIST."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord, RecordDict
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from medmnist_federated.task import FederatedResNet, load_centralized_dataset, test

app = ServerApp()


def weighted_average(results: list[RecordDict], weighted_by_key: str) -> MetricRecord:
    """Weighted average of client MetricRecords."""
    all_keys: set[str] = set()
    for rd in results:
        for k in rd["metrics"]:
            if k != weighted_by_key:
                all_keys.add(k)

    aggregated: dict[str, float] = {}
    for key in all_keys:
        weighted_sum, total_weight = 0.0, 0.0
        for rd in results:
            metrics = rd["metrics"]
            weight = float(metrics[weighted_by_key])
            if key in metrics:
                weighted_sum += float(metrics[key]) * weight
                total_weight += weight
        if total_weight > 0:
            aggregated[key] = weighted_sum / total_weight

    metrics_str = ", ".join(f"{k}: {v:.4f}" for k, v in sorted(aggregated.items()))
    print(f"  [Aggregated Client Metrics] {metrics_str}")
    return MetricRecord(aggregated)


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Orchestrate federated fine-tuning of ResNet-18 on OrganAMNIST."""

    num_rounds       = int(context.run_config["num-server-rounds"])
    fraction_train   = float(context.run_config.get("fraction-train", 1.0))
    fraction_eval    = float(context.run_config["fraction-evaluate"])
    lr               = float(context.run_config["learning-rate"])
    finetune_mode    = context.run_config.get("finetune-mode", "full")
    partitioner_type = context.run_config.get("partitioner", "iid")
    alpha            = float(context.run_config.get("alpha", 0.5))
    num_cls_part     = int(context.run_config.get("num-classes-per-partition", 3))

    print("\n" + "="*60)
    print("  Federated ResNet-18 Fine-tuning on OrganAMNIST")
    print("="*60)
    print(f"  Fine-tune mode    : {finetune_mode}")
    print(f"  Partitioner       : {partitioner_type}", end="")
    if partitioner_type == "dirichlet":
        print(f" (alpha={alpha})", end="")
    elif partitioner_type == "pathological":
        print(f" (classes/node={num_cls_part})", end="")
    print()
    print(f"  FL rounds         : {num_rounds}")
    print(f"  Fraction train    : {fraction_train}")
    print(f"  Fraction evaluate : {fraction_eval}")
    print(f"  Learning rate     : {lr}")
    print("="*60 + "\n")

    global_model = FederatedResNet(mode=finetune_mode)
    arrays = ArrayRecord(global_model.state_dict())

    strategy = FedAvg(
        fraction_train=fraction_train,
        fraction_evaluate=fraction_eval,
        evaluate_metrics_aggr_fn=weighted_average,
        train_metrics_aggr_fn=weighted_average,
    )

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    print("\nSaving final model to 'final_resnet18_organamnist.pt' ...")
    torch.save(result.arrays.to_torch_state_dict(),
               "final_resnet18_organamnist.pt")
    print("Done.")


def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """Centralized evaluation on the full OrganAMNIST test set."""
    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cpu")
    )

    model = FederatedResNet()
    model.load_state_dict(arrays.to_torch_state_dict())

    testloader = load_centralized_dataset()
    loss, acc = test(model, testloader, device)

    print(f"  [Global Eval] Round {server_round:>2d} — "
          f"loss: {loss:.4f} | accuracy: {acc*100:.2f}%")

    return MetricRecord({"accuracy": acc, "loss": loss})
