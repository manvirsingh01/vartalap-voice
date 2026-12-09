## `model.safetensors`

- Format: **safetensors**, 467 tensors, file 1,603,516,600 bytes, header 56,888 bytes (header SHA-256 `366f7cf2e5b8a70d…`)
- Parameters: **801.73M** (801,729,856); dtypes: BF16 801.73M
- REA evidence id: `ev_488d617b803ffbd48e579b01ff9920f22fd5c73d4bd8c0cc44bca8c3994e768e`

### Top-level modules

| Module | Tensors | Parameters | Share |
| --- | ---: | ---: | ---: |
| `base_lm` | 218 | 433.87M | 54.1% |
| `feat_decoder` | 87 | 123.95M | 15.5% |
| `feat_encoder` | 76 | 119.62M | 14.9% |
| `residual_lm` | 73 | 119.56M | 14.9% |
| `enc_to_lm_proj` | 2 | 1.05M | 0.1% |
| `lm_to_dit_proj` | 2 | 1.05M | 0.1% |
| `res_to_dit_proj` | 2 | 1.05M | 0.1% |
| `stop_proj` | 2 | 1.05M | 0.1% |
| `fsq_layer` | 4 | 525.57K | 0.1% |
| `stop_head` | 1 | 2.05K | 0.0% |

### Repeated transformer stacks

| Stack | Layers |
| --- | ---: |
| `base_lm.layers` | 24 |
| `feat_decoder.estimator.decoder.layers` | 8 |
| `feat_encoder.encoder.layers` | 8 |
| `residual_lm.layers` | 8 |

### Tensor shapes (layer index collapsed to N)

| Tensor | dtype | Shape |
| --- | --- | --- |
| `base_lm.embed_tokens.weight` | BF16 | 73448 × 1024 |
| `base_lm.layers.N.input_layernorm.weight` | BF16 | 1024 |
| `base_lm.layers.N.mlp.down_proj.weight` | BF16 | 1024 × 4096 |
| `base_lm.layers.N.mlp.gate_proj.weight` | BF16 | 4096 × 1024 |
| `base_lm.layers.N.mlp.up_proj.weight` | BF16 | 4096 × 1024 |
| `base_lm.layers.N.post_attention_layernorm.weight` | BF16 | 1024 |
| `base_lm.layers.N.self_attn.k_proj.weight` | BF16 | 128 × 1024 |
| `base_lm.layers.N.self_attn.o_proj.weight` | BF16 | 1024 × 1024 |
| `base_lm.layers.N.self_attn.q_proj.weight` | BF16 | 1024 × 1024 |
| `base_lm.layers.N.self_attn.v_proj.weight` | BF16 | 128 × 1024 |
| `base_lm.norm.weight` | BF16 | 1024 |
| `enc_to_lm_proj.bias` | BF16 | 1024 |
| `enc_to_lm_proj.weight` | BF16 | 1024 × 1024 |
| `feat_decoder.estimator.cond_proj.bias` | BF16 | 1024 |
| `feat_decoder.estimator.cond_proj.weight` | BF16 | 1024 × 64 |
| `feat_decoder.estimator.decoder.layers.N.input_layernorm.weight` | BF16 | 1024 |
| `feat_decoder.estimator.decoder.layers.N.mlp.down_proj.weight` | BF16 | 1024 × 4096 |
| `feat_decoder.estimator.decoder.layers.N.mlp.gate_proj.weight` | BF16 | 4096 × 1024 |
| `feat_decoder.estimator.decoder.layers.N.mlp.up_proj.weight` | BF16 | 4096 × 1024 |
| `feat_decoder.estimator.decoder.layers.N.post_attention_layernorm.weight` | BF16 | 1024 |
| `feat_decoder.estimator.decoder.layers.N.self_attn.k_proj.weight` | BF16 | 128 × 1024 |
| `feat_decoder.estimator.decoder.layers.N.self_attn.o_proj.weight` | BF16 | 1024 × 1024 |
| `feat_decoder.estimator.decoder.layers.N.self_attn.q_proj.weight` | BF16 | 1024 × 1024 |
| `feat_decoder.estimator.decoder.layers.N.self_attn.v_proj.weight` | BF16 | 128 × 1024 |
| `feat_decoder.estimator.decoder.norm.weight` | BF16 | 1024 |
| `feat_decoder.estimator.delta_time_mlp.linear_1.bias` | BF16 | 1024 |
| `feat_decoder.estimator.delta_time_mlp.linear_1.weight` | BF16 | 1024 × 1024 |
| `feat_decoder.estimator.delta_time_mlp.linear_2.bias` | BF16 | 1024 |
| `feat_decoder.estimator.delta_time_mlp.linear_2.weight` | BF16 | 1024 × 1024 |
| `feat_decoder.estimator.in_proj.bias` | BF16 | 1024 |
| `feat_decoder.estimator.in_proj.weight` | BF16 | 1024 × 64 |
| `feat_decoder.estimator.out_proj.bias` | BF16 | 64 |
| `feat_decoder.estimator.out_proj.weight` | BF16 | 64 × 1024 |
| `feat_decoder.estimator.time_mlp.linear_1.bias` | BF16 | 1024 |
| `feat_decoder.estimator.time_mlp.linear_1.weight` | BF16 | 1024 × 1024 |
| `feat_decoder.estimator.time_mlp.linear_2.bias` | BF16 | 1024 |
| `feat_decoder.estimator.time_mlp.linear_2.weight` | BF16 | 1024 × 1024 |
| `feat_encoder.encoder.layers.N.input_layernorm.weight` | BF16 | 1024 |
| `feat_encoder.encoder.layers.N.mlp.down_proj.weight` | BF16 | 1024 × 4096 |
| `feat_encoder.encoder.layers.N.mlp.gate_proj.weight` | BF16 | 4096 × 1024 |
| `feat_encoder.encoder.layers.N.mlp.up_proj.weight` | BF16 | 4096 × 1024 |
| `feat_encoder.encoder.layers.N.post_attention_layernorm.weight` | BF16 | 1024 |
| `feat_encoder.encoder.layers.N.self_attn.k_proj.weight` | BF16 | 128 × 1024 |
| `feat_encoder.encoder.layers.N.self_attn.o_proj.weight` | BF16 | 1024 × 1024 |
| `feat_encoder.encoder.layers.N.self_attn.q_proj.weight` | BF16 | 1024 × 1024 |
| `feat_encoder.encoder.layers.N.self_attn.v_proj.weight` | BF16 | 128 × 1024 |
| `feat_encoder.encoder.norm.weight` | BF16 | 1024 |
| `feat_encoder.in_proj.bias` | BF16 | 1024 |
| `feat_encoder.in_proj.weight` | BF16 | 1024 × 64 |
| `feat_encoder.special_token` | BF16 | 1 × 1 × 1 × 1024 |
| `fsq_layer.in_proj.bias` | BF16 | 256 |
| `fsq_layer.in_proj.weight` | BF16 | 256 × 1024 |
| `fsq_layer.out_proj.bias` | BF16 | 1024 |
| `fsq_layer.out_proj.weight` | BF16 | 1024 × 256 |
| `lm_to_dit_proj.bias` | BF16 | 1024 |
| `lm_to_dit_proj.weight` | BF16 | 1024 × 1024 |
| `res_to_dit_proj.bias` | BF16 | 1024 |
| `res_to_dit_proj.weight` | BF16 | 1024 × 1024 |
| `residual_lm.layers.N.input_layernorm.weight` | BF16 | 1024 |
| `residual_lm.layers.N.mlp.down_proj.weight` | BF16 | 1024 × 4096 |
| `residual_lm.layers.N.mlp.gate_proj.weight` | BF16 | 4096 × 1024 |
| `residual_lm.layers.N.mlp.up_proj.weight` | BF16 | 4096 × 1024 |
| `residual_lm.layers.N.post_attention_layernorm.weight` | BF16 | 1024 |
| `residual_lm.layers.N.self_attn.k_proj.weight` | BF16 | 128 × 1024 |
| `residual_lm.layers.N.self_attn.o_proj.weight` | BF16 | 1024 × 1024 |
| `residual_lm.layers.N.self_attn.q_proj.weight` | BF16 | 1024 × 1024 |
| `residual_lm.layers.N.self_attn.v_proj.weight` | BF16 | 128 × 1024 |
| `residual_lm.norm.weight` | BF16 | 1024 |
| `stop_head.weight` | BF16 | 2 × 1024 |
| `stop_proj.bias` | BF16 | 1024 |
| `stop_proj.weight` | BF16 | 1024 × 1024 |


## `audiovae.pth`

- Format: **pytorch-zip**, 299 tensors, file 346,023,712 bytes, header 53,090 bytes (header SHA-256 `07d46aa175a31381…`)
- Parameters: **86.48M** (86,483,330); dtypes: float32 86.48M
- REA evidence id: `ev_49712392f848404d2e8aebd6e5b3ab52999b190584c7694551cbb153ab37b6f4`

### Top-level modules

| Module | Tensors | Parameters | Share |
| --- | ---: | ---: | ---: |
| `state_dict` | 299 | 86.48M | 100.0% |

### Tensor shapes (layer index collapsed to N)

| Tensor | dtype | Shape |
| --- | --- | --- |
| `state_dict.encoder.fc_mu.bias` | float32 | 64 |
| `state_dict.encoder.fc_mu.weight_g` | float32 | 64 × 1 × 1 |
| `state_dict.encoder.fc_mu.weight_v` | float32 | 64 × 2048 × 3 |
| `state_dict.encoder.fc_logvar.bias` | float32 | 64 |
| `state_dict.encoder.fc_logvar.weight_g` | float32 | 64 × 1 × 1 |
| `state_dict.encoder.fc_logvar.weight_v` | float32 | 64 × 2048 × 3 |
| `state_dict.encoder.block.N.bias` | float32 | 64 |
| `state_dict.encoder.block.N.weight_g` | float32 | 64 × 1 × 1 |
| `state_dict.encoder.block.N.weight_v` | float32 | 64 × 1 × 7 |
| `state_dict.encoder.block.N.block.N.block.N.alpha` | float32 | 1 × 64 × 1 |
| `state_dict.encoder.block.N.block.N.block.N.bias` | float32 | 64 |
| `state_dict.encoder.block.N.block.N.block.N.weight_g` | float32 | 64 × 1 × 1 |
| `state_dict.encoder.block.N.block.N.block.N.weight_v` | float32 | 64 × 1 × 7 |
| `state_dict.encoder.block.N.block.N.alpha` | float32 | 1 × 64 × 1 |
| `state_dict.encoder.block.N.block.N.bias` | float32 | 128 |
| `state_dict.encoder.block.N.block.N.weight_g` | float32 | 128 × 1 × 1 |
| `state_dict.encoder.block.N.block.N.weight_v` | float32 | 128 × 64 × 4 |
| `state_dict.decoder.model.N.bias` | float32 | 64 |
| `state_dict.decoder.model.N.weight_g` | float32 | 64 × 1 × 1 |
| `state_dict.decoder.model.N.weight_v` | float32 | 64 × 1 × 7 |
| `state_dict.decoder.model.N.block.N.alpha` | float32 | 1 × 2048 × 1 |
| `state_dict.decoder.model.N.block.N.bias` | float32 | 1024 |
| `state_dict.decoder.model.N.block.N.weight_g` | float32 | 2048 × 1 × 1 |
| `state_dict.decoder.model.N.block.N.weight_v` | float32 | 2048 × 1024 × 14 |
| `state_dict.decoder.model.N.block.N.block.N.alpha` | float32 | 1 × 1024 × 1 |
| `state_dict.decoder.model.N.block.N.block.N.bias` | float32 | 1024 |
| `state_dict.decoder.model.N.block.N.block.N.weight_g` | float32 | 1024 × 1 × 1 |
| `state_dict.decoder.model.N.block.N.block.N.weight_v` | float32 | 1024 × 1 × 7 |
| `state_dict.decoder.model.N.alpha` | float32 | 1 × 64 × 1 |

