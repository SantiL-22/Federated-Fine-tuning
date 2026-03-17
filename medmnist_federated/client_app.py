"""medmnist_federated: ClientApp for federated ResNet-18 on OrganAMNIST."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from medmnist_federated.task import FederatedResNet, load_data
from medmnist_federated.task import test as test_fn
from medmnist_federated.task import train as train_fn

app = ClientApp()


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_model(context: Context) -> FederatedResNet:
    mode = context.run_config.get("finetune-mode", "full")
    return FederatedResNet(mode=mode)


@app.train()
def train(msg: Message, context: Context):
    """Train the ResNet-18 on the client's local OrganAMNIST partition."""

    model = _build_model(context)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = _get_device()
    model.to(device)

    partition_id = context.node_config["partition-id"]
    num_parts    = context.node_config["num-partitions"]
    batch_size   = int(context.run_config["batch-size"])
    local_epochs = int(context.run_config["local-epochs"])
    lr           = float(msg.content["config"]["lr"])
    partitioner  = context.run_config.get("partitioner", "iid")
    alpha        = float(context.run_config.get("alpha", 0.5))
    num_cls_part = int(context.run_config.get("num-classes-per-partition", 3))

    trainloader, _ = load_data(
        partition_id, num_parts, batch_size,
        partitioner_type=partitioner,
        alpha=alpha,
        num_classes_per_partition=num_cls_part,
    )

    metrics = train_fn(model, trainloader, local_epochs, lr, device)
    metrics["num-examples"] = len(trainloader.dataset)

    content = RecordDict({
        "arrays":  ArrayRecord(model.state_dict()),
        "metrics": MetricRecord(metrics),
    })
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the global ResNet-18 on the client's local validation split."""

    model = _build_model(context)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = _get_device()
    model.to(device)

    partition_id = context.node_config["partition-id"]
    num_parts    = context.node_config["num-partitions"]
    batch_size   = int(context.run_config["batch-size"])
    partitioner  = context.run_config.get("partitioner", "iid")
    alpha        = float(context.run_config.get("alpha", 0.5))
    num_cls_part = int(context.run_config.get("num-classes-per-partition", 3))

    _, valloader = load_data(
        partition_id, num_parts, batch_size,
        partitioner_type=partitioner,
        alpha=alpha,
        num_classes_per_partition=num_cls_part,
    )

    eval_loss, eval_acc = test_fn(model, valloader, device)

    content = RecordDict({
        "metrics": MetricRecord({
            "eval_loss":    eval_loss,
            "eval_acc":     eval_acc,
            "num-examples": len(valloader.dataset),
        }),
    })
    return Message(content=content, reply_to=msg)
