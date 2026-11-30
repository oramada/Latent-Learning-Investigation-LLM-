"""Estimate the dense training operations for the Stage II-B implementations."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DenseCost:
    width: int
    layers: int
    vocabulary: int
    projection_weights: int
    head_extra_weights: int
    encoder_prefix: bool
    latent_width: int = 256

    @classmethod
    def from_config(cls, architecture: str, config) -> 'DenseCost':
        width = config.hidden_size
        if architecture == 'gpt2':
            intermediate = config.n_inner or 4 * width
            projections = 4 * width * width + 2 * width * intermediate
        elif architecture == 'smollm2':
            head_dim = config.head_dim or width // config.num_attention_heads
            query = config.num_attention_heads * head_dim
            kv = config.num_key_value_heads * head_dim
            projections = 2 * width * (query + kv) + 3 * width * config.intermediate_size
            if query != width:
                raise ValueError('the deployed SmolLM2 dense cost expects its attention width to match the hidden width')
        elif architecture == 'bert':
            projections = 4 * width * width + 2 * width * config.intermediate_size
        else:
            raise ValueError(f'no dense cost model for {architecture}')
        bert = architecture == 'bert'
        return cls(width, config.num_hidden_layers, config.vocab_size, projections,
                   width * width if bert else 0, bert)

    def encoder(self, rows: int, length: int) -> int:
        linear = 2 * rows * length * self.projection_weights
        attention = 4 * rows * length * length * self.width
        return self.layers * (linear + attention)

    def microbatch(self, rows: int, length: int, views: int = 0, span: int = 0,
                   prefix: int = 0) -> dict[str, int]:
        if rows < 1 or length < 1 or not 0 <= views <= rows or views and span < 1:
            raise ValueError('invalid training workload')
        if views and self.encoder_prefix and not 1 <= prefix <= length:
            raise ValueError('masked hybrid requires its isolated prefix length')
        base_forward = self.encoder(rows, length) + 2 * rows * length * (
            self.width * self.vocabulary + self.head_extra_weights)
        if views:
            d = self.latent_width
            online_weights = self.width * d + 6 * d * d
            online = 2 * views * online_weights
            prefix_pass = self.encoder(views, prefix) if self.encoder_prefix else 0
            target_pass = self.encoder(views, span) + 2 * views * self.width * d
        else:
            online = prefix_pass = target_pass = 0
        return {'base_forward': base_forward, 'prefix_forward': prefix_pass,
                'target_forward': target_pass, 'predictor_forward': online,
                'backward': 2 * (base_forward + prefix_pass + online)}


def update_arithmetic(trainable_parameters: int, moving_average_parameters: int) -> dict[str, int]:
    """Approximate scalar arithmetic with one clipping and AdamW update and one EMA."""
    return {'optimizer_arithmetic': 17 * trainable_parameters,
            'ema_arithmetic': 3 * moving_average_parameters}
