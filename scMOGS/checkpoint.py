"""Load existing scMOGS state dictionaries after internal attribute renaming."""
from collections import OrderedDict


LEGACY_PARAMETER_NAMES = {
    'gcs': 'graph_layers',
    'embedding1': 'input_encoders',
    'adapt_ws': 'type_projections',
    'k_linears': 'key_projections',
    'q_linears': 'query_projections',
    'v_linears': 'value_projections',
    'a_linears': 'output_projections',
    'relation_pri': 'relation_attention_scale',
    'relation_att': 'relation_key_transforms',
    'relation_msg': 'relation_value_transforms',
    'skip': 'residual_logits',
    'norms': 'type_norms',
}


def remap_legacy_state_dict(state_dict):
    """Accept old or current names without modifying the supplied dictionary.

    Preserve PyTorch module-version metadata and reject ambiguous duplicate
    keys instead of silently choosing one set of weights.
    """
    def rename(key):
        return '.'.join(LEGACY_PARAMETER_NAMES.get(part, part) for part in key.split('.'))

    converted = OrderedDict()
    for key, value in state_dict.items():
        target = rename(key)
        if target in converted:
            raise ValueError('Conflicting legacy and current checkpoint keys: ' + target)
        converted[target] = value
    if hasattr(state_dict, '_metadata'):
        converted._metadata = OrderedDict((rename(key), value) for key, value in state_dict._metadata.items())
    return converted
