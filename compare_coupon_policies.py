"""Compare contextual allocation with a fixed coupon on matched campaigns."""

import argparse
import json
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
import platform

import numpy as np

from contextual_bandit import CouponBanditEnvironment
from project_pipeline import ProjectConfig, build_demo_population, format_action, run_project

POPULATION_SEED = 42


def fixed_campaign(env, action, user_indices, budget):
    """Issue a preselected coupon while affordable; otherwise issue none."""
    face_value = env.coupon_value(action)
    metrics = []
    spent = 0.0
    for user_index in user_indices:
        chosen = action if face_value <= budget - spent else None
        sampled, cost, _ = env.step(user_index, chosen)
        spent += cost
        metrics.append((env.expected_reward(user_index, chosen), sampled, cost))
    return np.asarray(metrics)


def compare(config, users, parameters, window, fixed_action):
    learner = run_project(config, users=users, parameters=parameters).history
    rng = np.random.default_rng(config.seed + 1)
    # Keep the stream contract explicit, and check it against the learner.
    indices = [int(rng.integers(0, len(users))) for _ in range(config.steps)]
    if learner.user_id.tolist() != users.iloc[indices].user_id.tolist():
        raise ValueError("policy streams do not match")
    env = CouponBanditEnvironment(
        users, parameters, seed=config.seed, cost_penalty=config.cost_penalty,
        feedback_batch_size=config.feedback_batch_size,
    )
    fixed = fixed_campaign(env, fixed_action, indices, config.budget)
    final = learner.tail(window)
    base_window = fixed[-window:]
    return {
        "policy_seed": config.seed,
        "shared": {
            "final_expected_reward": float(final.expected_reward.mean()),
            "final_sampled_reward": float(final.reward.mean()),
            "campaign_cost": float(learner.cost.sum()),
            "final_feasible_oracle_reward": float(final.oracle_expected_reward.mean()),
        },
        "fixed": {
            "final_expected_reward": float(base_window[:, 0].mean()),
            "final_sampled_reward": float(base_window[:, 1].mean()),
            "campaign_cost": float(fixed[:, 2].sum()),
        },
    }


def evaluate(config, window, seeds):
    if not 1 <= window <= config.steps or seeds < 1:
        raise ValueError("provide positive seeds and a window within the campaign")
    config.validate()
    users, parameters = build_demo_population(config.users, POPULATION_SEED)
    env = CouponBanditEnvironment(users, parameters, cost_penalty=config.cost_penalty)
    fixed = max(
        env.actions,
        key=lambda action: sum(env.expected_reward(i, action) for i in range(len(users))),
    )
    rows = []
    for seed in range(seeds):
        print(f"Comparing campaign seed {seed}", flush=True)
        rows.append(compare(replace(config, seed=seed), users, parameters, window, fixed))
    average = {
        name: {
            metric: float(np.mean([row[name][metric] for row in rows]))
            for metric in rows[0][name]
        }
        for name in ("shared", "fixed")
    }
    return {
        "config": {
            "population_seed": POPULATION_SEED, "users": config.users,
            "steps_per_policy": config.steps, "final_window": window,
            "budget_per_policy": config.budget, "alpha": config.alpha,
            "feedback_batch_size": config.feedback_batch_size,
            "cost_penalty": config.cost_penalty, "policy_seeds": list(range(seeds)),
        },
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in
               ("numpy", "pandas", "scipy", "scikit-learn", "openpyxl", "threadpoolctl")},
        },
        "fixed_coupon": format_action(fixed, env),
        "per_seed": rows,
        "means": average,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=500)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--window", type=int, default=1_000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--budget", type=float, default=120_000)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--feedback-batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    config = ProjectConfig(
        users=args.users, steps=args.steps, budget=args.budget, alpha=args.alpha,
        feedback_batch_size=args.feedback_batch_size,
    )
    result = evaluate(config, args.window, args.seeds)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
