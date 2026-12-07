"""Optional sparse batched PyTorch graph models with held-out validation."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from copsrobbers.game.rules import Board
from copsrobbers.graphs.structural import nodes
from copsrobbers.ml.models import ModelUnavailable, matrix


def _torch():
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise ModelUnavailable(f"PyTorch is unavailable: {exc}") from exc
    return torch


def _device(torch, requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise ModelUnavailable("CUDA was requested but no PyTorch CUDA device is available")
    return "cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu"


def _graph_tensors(torch, rows, graphs, use_nodes):
    cache = {}
    for row in rows:
        key = row["graph_id"]
        if key in cache:
            continue
        graph = graphs[key]
        edge = torch.tensor([(source, target) for u, v in graph.edges for source, target in ((u, v), (v, u))],
                            dtype=torch.long)
        if use_nodes:
            values = graph.graph.get("extended_ml_node_features")
            if values is None:
                values = nodes(Board(graph, distance_cache=0, require_connected=False))
            x = torch.tensor([[row["degree_centrality"], row["core_number"] / max(1, len(graph) - 1), row["local_clustering"]]
                              for row in values], dtype=torch.float32)
        else:
            x = torch.ones((len(graph), 1), dtype=torch.float32)
        cache[key] = (x, edge.reshape(-1, 2).T)
    return [cache[row["graph_id"]] for row in rows]


def _batch(torch, graphs, indexes, global_matrix, device):
    features, edges, batches = [], [], []
    offset = 0
    for i, index in enumerate(indexes):
        x, edge = graphs[index]
        features.append(x)
        edges.append(edge + offset)
        batches.append(torch.full((len(x),), i, dtype=torch.long))
        offset += len(x)
    x = torch.cat(features).to(device)
    edge = torch.cat(edges, dim=1).to(device)
    selected = None if global_matrix is None else torch.from_numpy(global_matrix[indexes]).to(device)
    return x, edge, torch.cat(batches).to(device), len(indexes), selected


def _batches(indexes, size):
    for start in range(0, len(indexes), size):
        yield indexes[start:start + size]


def _validate(torch, network, graphs, indexes, global_matrix, device, size, true, classes, centre, scale):
    output = []
    network.eval()
    with torch.inference_mode():
        for batch in _batches(indexes, size):
            result = network(*_batch(torch, graphs, batch, global_matrix, device)).cpu().numpy()
            output.extend(classes[result.argmax(axis=1)] if classes is not None else result[:, 0] * scale + centre)
    return float(np.mean(np.abs(np.asarray(output) - true[indexes])))


def _network_inputs(torch, architecture, variant, fields, rows, values, graphs, train, config, device, outputs,
                    scalar_heads=False):
    from copsrobbers.ml.gnn_layers import GraphNetwork

    tensors = _graph_tensors(torch, rows, graphs, variant != "topology")
    preprocessing = global_matrix = None
    if fields:
        preprocessing = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        x = matrix(values, fields)
        preprocessing.fit(x[train])
        global_matrix = preprocessing.transform(x).astype(np.float32)
    parameters = dict(input_dim=tensors[0][0].shape[1], hidden_dim=config["hidden_dim"], output_dim=outputs,
                      architecture="sage" if architecture == "graphsage" else architecture, depth=config["depth"],
                      global_dim=len(fields), dropout=config["dropout"], attention_heads=config["attention_heads"],
                      scalar_heads=scalar_heads)
    return GraphNetwork(**parameters).to(device), parameters, tensors, preprocessing, global_matrix


def _device_statistics(torch, device):
    return dict(device=device, torch_version=str(torch.__version__),
                gpu_model=torch.cuda.get_device_name() if device == "cuda" else None,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None)


def _weights(network):
    return {key: value.detach().cpu().numpy().copy() for key, value in network.state_dict().items()}


def fit_gnn(architecture, variant, fields, rows, values, truth, parts, graphs, classification, options):
    torch = _torch()
    config = options["gnn"]
    device = _device(torch, config["device"])
    if device == "cpu":
        torch.set_num_threads(1)
    elif device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(options["seed"])
    rng = np.random.default_rng(options["seed"])
    train = np.flatnonzero(parts == "train")
    validation = np.flatnonzero(parts == "validation")
    classes = np.unique(truth[train]).astype(int) if classification else None
    centre, scale = 0., 1.
    if classification:
        targets = {int(label): i for i, label in enumerate(classes)}
        encoded = torch.tensor([targets[int(truth[i])] for i in train], dtype=torch.long, device=device)
        class_weight = encoded.bincount().float().reciprocal()
        loss = torch.nn.CrossEntropyLoss(weight=class_weight)
    else:
        centre, scale = float(truth[train].mean()), float(truth[train].std()) or 1.0
        encoded = torch.tensor((truth[train] - centre) / scale, dtype=torch.float32, device=device)
        loss = torch.nn.SmoothL1Loss()
    network, parameters, tensors, preprocessing, global_matrix = _network_inputs(
        torch, architecture, variant, fields, rows, values, graphs, train, config, device, len(classes) if classification else 1,
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=config["learning_rate"])
    best_loss, best_weights, best_epoch = np.inf, None, 0
    batch_size = config["batch_size"]
    for epoch in range(1, config["epochs"] + 1):
        network.train()
        for positions in _batches(rng.permutation(len(train)), batch_size):
            optimizer.zero_grad()
            outputs = network(*_batch(torch, tensors, train[positions], global_matrix, device))
            labels = encoded[torch.as_tensor(positions, device=device)]
            cost = loss(outputs if classification else outputs[:, 0], labels)
            cost.backward()
            optimizer.step()
        score = _validate(torch, network, tensors, validation, global_matrix, device, batch_size, truth, classes, centre, scale)
        if score < best_loss:
            best_loss, best_epoch = score, epoch
            best_weights = _weights(network)
        if epoch - best_epoch >= config["patience"]:
            break
    if best_weights is None:
        raise ModelUnavailable("GNN produced a non-finite validation loss")
    return dict(backend="gnn", model_name=architecture, features=fields, classes=classes, classification=classification,
                network_parameters=parameters, state_dict=best_weights, preprocessing=preprocessing, variant=variant,
                batch_size=batch_size, target_centre=centre,
                target_scale=scale, best_epoch=best_epoch, epochs_completed=epoch,
                **_device_statistics(torch, device))


def _network_predictions(bundle, rows, values, graphs):
    torch = _torch()
    from copsrobbers.ml.gnn_layers import GraphNetwork

    device = _device(torch, "auto" if bundle["device"] == "cuda" else "cpu")
    if device == "cpu":
        torch.set_num_threads(1)
    network = GraphNetwork(**bundle["network_parameters"]).to(device)
    network.load_state_dict({key: torch.from_numpy(value).to(device) for key, value in bundle["state_dict"].items()})
    tensors = _graph_tensors(torch, rows, graphs, bundle["variant"] != "topology")
    global_matrix = (bundle["preprocessing"].transform(matrix(values, bundle["features"])).astype(np.float32)
                     if bundle["features"] else None)
    outputs = []
    network.eval()
    with torch.inference_mode():
        for batch in _batches(np.arange(len(rows)), bundle["batch_size"]):
            predicted = network(*_batch(torch, tensors, batch, global_matrix, device))
            outputs.append((predicted.softmax(dim=1) if bundle.get("classification") else predicted).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def predict_gnn(bundle, rows, values, graphs):
    predictions = _network_predictions(bundle, rows, values, graphs)
    if bundle["classification"]:
        return bundle["classes"][predictions.argmax(axis=1)], predictions
    return predictions[:, 0] * bundle["target_scale"] + bundle["target_centre"], None


def masked_head_loss(logits, expected, available):
    from torch.nn import functional as functional

    # Expected has already been filled at masked cells so absent labels cannot introduce NaNs.
    loss = functional.smooth_l1_loss(logits, expected, reduction="none")
    counts = available.sum(dim=0)
    means = (loss * available).sum(dim=0) / counts.clamp(min=1)
    return means.sum() / (counts > 0).sum().clamp(min=1)


def fit_multitask_gnn(architecture, variant, fields, rows, values, truth, parts, graphs, options):
    torch = _torch()
    config = options["gnn"]
    device = _device(torch, config["device"])
    if device == "cpu":
        torch.set_num_threads(1)
    else:
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(options["seed"])
    rng = np.random.default_rng(options["seed"])
    train = np.flatnonzero(parts == "train")
    validation = np.flatnonzero(parts == "validation")
    centre, scale = np.nanmean(truth[train], axis=0), np.nanstd(truth[train], axis=0)
    scale[scale == 0] = 1
    mask = torch.tensor(np.isfinite(truth), device=device)
    expected = torch.tensor(np.nan_to_num((truth - centre) / scale), dtype=torch.float32, device=device)
    network, parameters, tensors, preprocessing, global_matrix = _network_inputs(
        torch, architecture, variant, fields, rows, values, graphs, train, config, device, truth.shape[1], scalar_heads=True,
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=config["learning_rate"])
    batch_size = config["batch_size"]
    best_loss, best_weights, best_epoch = np.inf, None, 0
    for epoch in range(1, config["epochs"] + 1):
        network.train()
        for batch in _batches(rng.permutation(train), batch_size):
            optimizer.zero_grad()
            output = network(*_batch(torch, tensors, batch, global_matrix, device))
            selected = torch.as_tensor(batch, device=device)
            cost = masked_head_loss(output, expected[selected], mask[selected])
            cost.backward()
            optimizer.step()
        network.eval()
        with torch.inference_mode():
            raw = np.concatenate([network(*_batch(torch, tensors, batch, global_matrix, device)).cpu().numpy()
                                  for batch in _batches(validation, batch_size)])
        score = float(np.nanmean(np.nanmean(np.abs(raw * scale + centre - truth[validation]), axis=0)))
        if score < best_loss:
            best_loss, best_epoch, best_weights = score, epoch, _weights(network)
        if epoch - best_epoch >= config["patience"]:
            break
    if best_weights is None:
        raise ModelUnavailable("The joint model produced no finite validation loss")
    return dict(backend="gnn_multitask", model_name=architecture, features=fields, variant=variant,
                network_parameters=parameters, state_dict=best_weights, preprocessing=preprocessing, batch_size=batch_size,
                target_centre=centre.tolist(), target_scale=scale.tolist(), best_epoch=best_epoch, epochs_completed=epoch,
                **_device_statistics(torch, device))


def predict_multitask_gnn(bundle, rows, values, graphs):
    return _network_predictions(bundle, rows, values, graphs) * np.asarray(bundle["target_scale"]) + bundle["target_centre"]
