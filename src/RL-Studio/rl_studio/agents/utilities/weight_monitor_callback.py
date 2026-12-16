from stable_baselines3.common.callbacks import BaseCallback
import torch as th


class WeightFlexibilityCallback(BaseCallback):
    """
    Monitors whether actor and critic network weights and gradients are actively evolving
    or have become rigid/frozen during training.
    
    Logs statistics (L2 norm, std, mean, and gradient norm) to Stable-Baselines3 logger
    (compatible with TensorBoard and W&B/MLflow sinks).
    """

    def __init__(self, log_freq: int = 500, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq != 0:
            return True

        if not hasattr(self.model, "policy") or self.model.policy is None:
            return True

        try:
            # 1. Monitor Actor (Policy Network)
            if hasattr(self.model.policy, "actor"):
                total_actor_grad_norm = 0.0
                has_grad = False
                for name, param in self.model.policy.actor.named_parameters():
                    if param.requires_grad:
                        w_std = param.data.std().item() if param.data.numel() > 1 else 0.0
                        w_norm = param.data.norm(2).item()
                        
                        # Only log summary stats to avoid flooding tensorboard keys
                        if "weight" in name and "latent_pi" in name:
                            clean_name = name.replace(".", "_")
                            self.logger.record(f"weights_actor/{clean_name}_std", w_std)
                            self.logger.record(f"weights_actor/{clean_name}_norm", w_norm)

                        if param.grad is not None:
                            g_norm = param.grad.data.norm(2).item()
                            total_actor_grad_norm += g_norm ** 2
                            has_grad = True

                if has_grad:
                    self.logger.record("gradients/actor_total_norm", total_actor_grad_norm ** 0.5)

            # 2. Monitor Critic (Q-Networks)
            if hasattr(self.model.policy, "critic"):
                total_critic_grad_norm = 0.0
                has_critic_grad = False
                for name, param in self.model.policy.critic.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        g_norm = param.grad.data.norm(2).item()
                        total_critic_grad_norm += g_norm ** 2
                        has_critic_grad = True

                if has_critic_grad:
                    self.logger.record("gradients/critic_total_norm", total_critic_grad_norm ** 0.5)

        except Exception:
            pass

        return True
