def estimate_training_flops_per_token(
    vocab_size: int,
    context_length: int,
    d_model: int,
    d_ff: int,
    num_layers: int,
) -> int:
    """
    Estimate the FLOPs needed to process one token
    during Transformer training, including the
    forward and backward passes.
    """
    d = d_model
    f = d_ff
    L = num_layers
    T = context_length
    V = vocab_size

    # Parameters participating in dense matrix multiplies.
    attention_params = 4 * d * d
    ffn_params = 3 * d * f
    lm_head_params = d * V

    matmul_params = L * (attention_params + ffn_params) + lm_head_params

    # Forward + backward for linear projections.
    linear_flops = 6 * matmul_params

    # Forward + backward for dense attention matmuls.
    attention_flops = 12 * L * T * d

    return linear_flops + attention_flops
