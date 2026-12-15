"""FiLM actor-critic with support and query episodes for bitrate adaptation.

Full MAML differentiates through the inner REINFORCE updates while
holding the sampled trajectories fixed.
"""
from collections import OrderedDict
import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from torch.distributions import Categorical, kl_divergence
from torch.nn import functional as F
from .models import mlp
from .streaming import feasible_mask


class FiLMPolicy(nn.Module):
    def __init__(self, levels=5, hidden=64):
        super().__init__()
        self.levels = levels
        self.encoder = mlp(6, hidden, hidden)
        self.global_encoder = mlp(22, hidden, hidden)
        self.tile_encoder = mlp(6+5*levels, hidden, hidden)
        self.modulation = mlp(hidden, hidden, 2*hidden)
        self.actor = mlp(2*hidden, hidden, 2*levels)
        self.critic = mlp(2*hidden, hidden, 1)
        self.weight_head = mlp(hidden, hidden, 4)
        nn.init.zeros_(self.weight_head[-1].weight)
        nn.init.zeros_(self.weight_head[-1].bias)

    def forward(self, state, context, tiles):
        z = self.encoder(context)
        scale, shift = self.modulation(z).chunk(2, -1)
        hidden = self.tile_encoder(tiles)*(1+scale)+shift
        global_hidden = self.global_encoder(state)
        logits = self.actor(torch.cat([hidden, global_hidden.expand(len(tiles), -1)], -1))
        value = self.critic(torch.cat([hidden.mean(0), global_hidden], -1)).squeeze(-1)
        # Scale each base reward weight by a factor between 0.5 and 1.5.
        weights = (1+0.5*torch.tanh(self.weight_head(z)))*z.new_tensor([18, 1, 1, 1])
        return logits, value, weights


def forward(policy, parameters, observation):
    device = next(policy.parameters()).device
    arguments = tuple(torch.as_tensor(observation[k], dtype=torch.float32, device=device)
                      for k in ("global", "context", "tiles"))
    return functional_call(policy, parameters, arguments)


def select_actions(logits, observation, deterministic=False):
    remaining, sizes = observation["budget"], observation["sizes"]
    actions, masks = [], []
    for i in range(len(sizes)):
        allowed = feasible_mask(sizes, i, remaining, observation.get("option_mask"))
        if np.all(sizes[i] == 0):
            first_enabled = np.flatnonzero(allowed)[0]
            allowed[:] = False
            allowed[first_enabled] = True
        mask = torch.as_tensor(allowed, device=logits.device)
        enabled_indices = mask.nonzero(as_tuple=True)[0]
        # Restrict the distribution to enabled actions to keep entropy and KL gradients finite.
        distribution = Categorical(logits=logits[i, enabled_indices])
        local_action = distribution.logits.argmax() if deterministic else distribution.sample()
        action = enabled_indices[local_action]
        actions.append(int(action))
        masks.append(mask)
        remaining -= sizes[i, int(action)]
    return np.array(actions), torch.stack(masks)


def rollout(policy, parameters, env, deterministic=False):
    observation, done, trajectory = env.reset(), False, []
    while not done:
        with torch.no_grad():
            logits, _, weights = forward(policy, parameters, observation)
            actions, masks = select_actions(logits, observation, deterministic)
        following, _, done, info = env.step(actions)
        info["policy_weights"] = weights.tolist()
        info["policy_reward"] = float(np.dot(info["components"], weights.tolist()))
        info["actions"] = actions.tolist()
        trajectory.append((observation, actions, masks, info))
        observation = following
    return trajectory


def preference_target(context):
    """Set target reward weights from bandwidth scarcity and scene motion."""
    scarcity = torch.sigmoid(1-context[4])
    motion = torch.tanh(context[1])
    return torch.stack([18*(1-0.2*scarcity), 1+0.4*scarcity, 1+0.3*scarcity, 1+0.4*motion])


def policy_loss(policy, parameters, trajectory, anchor=None, discount=0.99, kl_weight=0.01,
                dynamic_rewards=False, reward_parameters=None):
    outputs = [forward(policy, parameters, obs) for obs, _, _, _ in trajectory]
    rewards = []
    for (obs, _, _, info), (_, _, weights) in zip(trajectory, outputs):
        components = weights.new_tensor(info["components"])
        if dynamic_rewards and reward_parameters is not None:
            # Treat the weights as constant w.r.t. the inner learner. Full MAML
            # can still learn how weighting support rewards affects query performance.
            selected_weights = forward(policy, reward_parameters, obs)[2]
        elif dynamic_rewards:
            selected_weights = weights.detach()
        else:
            selected_weights = weights.new_tensor(info["reward_weights"])
        rewards.append((components*selected_weights).sum()/18)
    running = rewards[0].new_zeros(())
    returns = []
    for reward in reversed(rewards):
        running = reward+discount*running
        returns.insert(0, running)
    losses = []
    for (obs, actions, masks, _), (logits, value, weights), target in zip(trajectory, outputs, returns):
        action = torch.as_tensor(actions, dtype=torch.long, device=logits.device)
        indices = [mask.nonzero(as_tuple=True)[0] for mask in masks]
        distributions = [Categorical(logits=logits[i, enabled]) for i, enabled in enumerate(indices)]
        local_actions = [(enabled == action[i]).nonzero(as_tuple=True)[0].squeeze(0)
                         for i, enabled in enumerate(indices)]
        log_probability = torch.stack([dist.log_prob(selected) for dist, selected in zip(distributions, local_actions)]).sum()
        advantage = target-value.detach()
        loss = -(discount**len(losses))*log_probability*advantage+0.5*(value-target).square()
        loss -= 0.001*torch.stack([dist.entropy() for dist in distributions]).mean()
        if anchor is not None:
            anchor_logits, _, _ = forward(policy, anchor, obs)
            priors = [Categorical(logits=anchor_logits[i, enabled].detach()) for i, enabled in enumerate(indices)]
            loss += kl_weight*torch.stack([kl_divergence(dist, prior) for dist, prior in zip(distributions, priors)]).sum()
        target_weights = preference_target(weights.new_tensor(obs["context"]))
        loss += 0.1*F.mse_loss(weights/weights.new_tensor([18, 1, 1, 1]), target_weights/weights.new_tensor([18, 1, 1, 1]))
        losses.append(loss)
    return torch.stack(losses).mean()


def adapt(policy, env_factory, inner_steps=1, inner_lr=0.001, first_order=False, dynamic_rewards=True):
    parameters = OrderedDict(policy.named_parameters())
    anchor = OrderedDict((name, p.detach()) for name, p in parameters.items())
    for step in range(inner_steps):
        # Separate the inner policy gradient from the meta-gradient through reward weights.
        reward_parameters = parameters if not first_order and dynamic_rewards else None
        if reward_parameters is not None:
            parameters = OrderedDict((n, p.clone()) for n, p in parameters.items())
        trajectories = rollout(policy, parameters, env_factory(step))
        loss = policy_loss(policy, parameters, trajectories, anchor=anchor, dynamic_rewards=dynamic_rewards,
                           reward_parameters=reward_parameters)
        gradients = torch.autograd.grad(loss, tuple(parameters.values()), create_graph=not first_order)
        parameters = OrderedDict((name, value-inner_lr*gradient)
                                 for (name, value), gradient in zip(parameters.items(), gradients))
    return parameters


def meta_train(policy, task_factories, iterations=10, inner_steps=1, inner_lr=0.001,
               outer_lr=0.0003, first_order=False, callback=None):
    """Train on separate support and query episodes from each task factory.

    Each factory maps an episode index to a fresh StreamingEnv. Use disjoint
    sequences and traces for the training, validation and test splits.
    """
    if not task_factories or iterations < 1 or inner_steps < 1:
        raise ValueError("Need tasks and positive training iteration counts")
    optimizer = torch.optim.Adam(policy.parameters(), lr=outer_lr)
    log = []
    for iteration in range(iterations):
        optimizer.zero_grad()
        losses, rewards = [], []
        for task in task_factories:
            episode_base = iteration*(inner_steps+1)
            adapted = adapt(policy, lambda i: task(episode_base+i), inner_steps, inner_lr, first_order)
            query = rollout(policy, adapted, task(episode_base+inner_steps))
            # Evaluate every query task with the same QoE weights.
            losses.append(policy_loss(policy, adapted, query, dynamic_rewards=False))
            rewards.append(float(np.mean([item[3]["reward"] for item in query])))
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite meta objective")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        row = {"iteration": iteration, "loss": float(loss.detach()),
               "query_reward": float(np.mean(rewards)), "gradient_norm": float(grad_norm)}
        log.append(row)
        if callback:
            callback(row)
    return log
