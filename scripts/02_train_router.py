"""Block 2b: Fast router distillation & per-head p_h calibration from cached teacher shards."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from zhav.losses import calibrate_per_head_p, multilevel_kl_loss, zhav_output_distill_loss


def wsd_multiplier(step: int, total: int, warmup: int = 20) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    decay_start = int(0.8 * total)
    if step < decay_start:
        return 1.0
    frac = (step - decay_start) / max(1, total - decay_start)
    return max(0.01, 1.0 - 0.99 * frac)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ZHA / ZHA-V routers from cached shards.")
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="checkpoints/zhav")
    parser.add_argument("--mode", type=str, default="zhav", choices=["zha", "zhav"])
    parser.add_argument("--chunk", type=int, default=4)
    parser.add_argument("--levels", type=int, default=6)
    parser.add_argument("--refs", type=int, default=16)
    parser.add_argument("--rotary_dim", type=int, default=64)
    parser.add_argument("--theta", type=float, default=1e7)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--peak_lr", type=float, default=0.032)
    parser.add_argument("--lambda_out", type=float, default=2.0)
    parser.add_argument("--p_train", type=float, default=0.90)
    parser.add_argument("--target_key_share", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=94121)
    parser.add_argument("--val_shards", type=int, default=4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_paths = sorted(Path(args.cache_dir).glob("shard_*.pt"))
    if len(shard_paths) < 2:
        raise RuntimeError(f"Need at least 2 shards in {args.cache_dir}, found {len(shard_paths)}")

    val_paths = shard_paths[-args.val_shards :] if len(shard_paths) > args.val_shards else shard_paths[-1:]
    train_paths = shard_paths[: len(shard_paths) - len(val_paths)] or shard_paths

    sample0 = torch.load(train_paths[0], map_location="cpu", weights_only=True)
    layer_ids = sorted(int(k) for k in sample0["layers"].keys())
    first_layer = sample0["layers"][layer_ids[0]]
    kv_heads, _, head_dim = first_layer["key"].shape

    torch.manual_seed(args.seed)
    params: dict[int, torch.Tensor] = {}
    initial: dict[int, torch.Tensor] = {}
    log_gates: dict[int, torch.Tensor] = {}
    opts: dict[int, torch.optim.AdamW] = {}

    for lid in layer_ids:
        init_t = torch.randn((kv_heads, args.refs, head_dim), dtype=torch.float32) * 0.2
        initial[lid] = init_t.clone()
        p_t = init_t.to(device).detach().requires_grad_(True)
        params[lid] = p_t
        opt_params = [p_t]
        if args.mode == "zhav":
            g_t = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
            log_gates[lid] = g_t
            opt_params.append(g_t)
        opts[lid] = torch.optim.AdamW(opt_params, lr=args.peak_lr, betas=(0.9, 0.95), eps=1e-15, weight_decay=0.0)

    def evaluate_shards(paths: list[Path]) -> dict[int, dict[str, float]]:
        agg: dict[int, dict[str, float]] = {lid: {"kl": 0.0, "out_mse": 0.0, "n": 0} for lid in layer_ids}
        with torch.no_grad():
            for sp in paths:
                shard = torch.load(sp, map_location="cpu", weights_only=True)
                pos = torch.tensor(shard["positions"], device=device, dtype=torch.long)
                for lid in layer_ids:
                    ld = shard["layers"][lid]
                    k = ld["key"].to(device)
                    v = ld["value"].to(device)
                    q = ld["queries"].to(device)
                    o_dense = ld["dense_outputs"].to(device)
                    sc = float(ld["scale"])
                    gate = log_gates[lid].exp() if args.mode == "zhav" else 0.0
                    _, det = zhav_output_distill_loss(
                        k, v, q, pos, params[lid], sc, dense_outputs=o_dense,
                        chunk=args.chunk, rotary_dim=args.rotary_dim, theta=args.theta,
                        max_levels=args.levels, p=args.p_train,
                        lambda_out=1.0, residual_gate=gate,
                    )
                    agg[lid]["kl"] += det["kl"]
                    agg[lid]["out_mse"] += det["out_mse"]
                    agg[lid]["n"] += 1
        return {
            lid: {"kl": v["kl"] / v["n"], "out_mse": v["out_mse"] / v["n"]}
            for lid, v in agg.items()
        }

    val_before = evaluate_shards(val_paths)
    total_steps = args.epochs * len(train_paths)
    t0 = time.perf_counter()

    step = 0
    for epoch in range(args.epochs):
        for sp in train_paths:
            shard = torch.load(sp, map_location="cpu", weights_only=True)
            pos = torch.tensor(shard["positions"], device=device, dtype=torch.long)
            lr_now = args.peak_lr * wsd_multiplier(step, total_steps)
            for lid in layer_ids:
                ld = shard["layers"][lid]
                k = ld["key"].to(device)
                v = ld["value"].to(device)
                q = ld["queries"].to(device)
                o_dense = ld["dense_outputs"].to(device)
                sc = float(ld["scale"])

                opts[lid].zero_grad(set_to_none=True)
                for pg in opts[lid].param_groups:
                    pg["lr"] = lr_now

                if args.mode == "zha":
                    loss, _ = multilevel_kl_loss(
                        k, q, pos, params[lid], sc,
                        chunk=args.chunk, rotary_dim=args.rotary_dim, theta=args.theta, max_levels=args.levels,
                    )
                else:
                    loss, _ = zhav_output_distill_loss(
                        k, v, q, pos, params[lid], sc, dense_outputs=o_dense,
                        chunk=args.chunk, rotary_dim=args.rotary_dim, theta=args.theta,
                        max_levels=args.levels, p=args.p_train,
                        lambda_out=args.lambda_out, residual_gate=log_gates[lid].exp(),
                    )
                loss.backward()
                clip_targets = [params[lid]] + ([log_gates[lid]] if args.mode == "zhav" else [])
                torch.nn.utils.clip_grad_norm_(clip_targets, 1.0)
                opts[lid].step()
            step += 1

    train_secs = time.perf_counter() - t0
    val_after = evaluate_shards(val_paths)

    # Calibrate per-head p_h on the first validation shard per layer.
    cal_shard = torch.load(val_paths[0], map_location="cpu", weights_only=True)
    cal_pos = torch.tensor(cal_shard["positions"], device=device, dtype=torch.long)
    head_p_dict: dict[int, torch.Tensor] = {}
    cal_summary: dict[int, dict[str, object]] = {}
    for lid in layer_ids:
        ld = cal_shard["layers"][lid]
        gate_val = float(log_gates[lid].exp().item()) if args.mode == "zhav" else 0.0
        hp, summ = calibrate_per_head_p(
            ld["key"].to(device), ld["value"].to(device), ld["queries"].to(device),
            cal_pos, params[lid].detach(), float(ld["scale"]),
            target_key_share=args.target_key_share,
            chunk=args.chunk, rotary_dim=args.rotary_dim, theta=args.theta,
            max_levels=args.levels, emit_residuals=(args.mode == "zhav"),
            residual_gate=gate_val, dense_outputs=ld["dense_outputs"].to(device),
        )
        head_p_dict[lid] = hp.cpu()
        cal_summary[lid] = summ

    router_payload = {
        "mode": args.mode,
        "chunk": args.chunk,
        "levels": args.levels,
        "R": args.refs,
        "refs": {lid: params[lid].detach().cpu() for lid in layer_ids},
        "initial": initial,
        "residual_gates": {lid: float(log_gates[lid].exp().item()) for lid in log_gates},
    }
    torch.save(router_payload, out_dir / "router.pt")
    torch.save({"head_p": head_p_dict, "summary": cal_summary}, out_dir / "head_p.pt")

    metrics = {
        "mode": args.mode,
        "geometry": f"C{args.chunk} L{args.levels} R{args.refs}",
        "train_seconds": train_secs,
        "steps": step,
        "val_before": val_before,
        "val_after": val_after,
        "calibration": cal_summary,
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Training complete in {train_secs:.1f}s -> saved {out_dir / 'router.pt'}")


if __name__ == "__main__":
    main()
