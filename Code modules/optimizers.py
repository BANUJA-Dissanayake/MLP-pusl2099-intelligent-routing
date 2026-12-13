"""
SECTION B - The 6 optimizers (g = gradient, w = weight, lr = learning rate)

    SGD      : w = w - lr * g
    Momentum : v = b*v + g ;  w = w - lr * v                       (b = 0.9)
    NAG      : v = b*v + g ;  w = w - lr * (g + b*v)               (b = 0.9)
    AdaGrad  : c = c + g^2 ;  w = w - lr * g / (sqrt(c) + eps)
    RMSprop  : c = r*c + (1-r)*g^2 ;  w = w - lr * g / (sqrt(c) + eps)   (r = 0.9)
    Adam     : m = b1*m + (1-b1)*g ;  v = b2*v + (1-b2)*g^2
               m_hat = m / (1 - b1^t) ; v_hat = v / (1 - b2^t)
               w = w - lr * m_hat / (sqrt(v_hat) + eps)            (b1 = 0.9, b2 = 0.999)

Every update touches each weight a constant number of times -> O(1) per
parameter, O(P) per step (see complexity.py, Section C).
"""
import numpy as np


def create_optimizer_state(params):
    return {k: np.zeros_like(v) for k, v in params.items()}


def apply_optimizer_step(opt_name, params, grads, state, step_count, lr=0.01):
    eps = 1e-8
    for k in params:
        g = grads[k]
        if opt_name == "SGD":
            params[k] -= lr * g
        elif opt_name == "Momentum":
            # Classic momentum: v accumulates past gradients
            beta = 0.9
            state["v"][k] = beta * state["v"][k] + g
            params[k] -= lr * state["v"][k]
        elif opt_name == "NAG":
            # Nesterov Accelerated Gradient (look-ahead form, same classic
            # convention as Momentum above)
            beta = 0.9
            state["v"][k] = beta * state["v"][k] + g
            params[k] -= lr * (g + beta * state["v"][k])
        elif opt_name == "AdaGrad":
            state["cache"][k] += g * g
            params[k] -= (lr / (np.sqrt(state["cache"][k]) + eps)) * g
        elif opt_name == "RMSprop":
            rho = 0.9
            state["cache"][k] = rho * state["cache"][k] + (1.0 - rho) * (g * g)
            params[k] -= (lr / (np.sqrt(state["cache"][k]) + eps)) * g
        elif opt_name == "Adam":
            beta1, beta2 = 0.9, 0.999
            state["m"][k] = beta1 * state["m"][k] + (1.0 - beta1) * g
            state["v"][k] = beta2 * state["v"][k] + (1.0 - beta2) * (g * g)
            m_hat = state["m"][k] / (1.0 - beta1 ** step_count)
            v_hat = state["v"][k] / (1.0 - beta2 ** step_count)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
