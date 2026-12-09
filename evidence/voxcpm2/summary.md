## `model.safetensors.header-only`

- Format: **safetensors**, 577 tensors, file 4,580,080,592 bytes, header 71,504 bytes (header SHA-256 `fc1d8396b1114f5f…`)
- Parameters: **2.29B** (2,290,004,544); dtypes: BF16 2.29B
- REA evidence id: `ev_df11a4965d2d22c0e30a08ef5c48c60357ba0d2e8b4762dd722f05231d8982c7`

### Top-level modules

| Module | Tensors | Parameters | Share |
| --- | ---: | ---: | ---: |
| `base_lm` | 254 | 1.47B | 64.3% |
| `residual_lm` | 73 | 377.52M | 16.5% |
| `feat_decoder` | 123 | 212.04M | 9.3% |
| `feat_encoder` | 112 | 207.71M | 9.1% |
| `fusion_concat_proj` | 2 | 8.39M | 0.4% |
| `stop_proj` | 2 | 4.20M | 0.2% |
| `fsq_layer` | 4 | 2.10M | 0.1% |
| `enc_to_lm_proj` | 2 | 2.10M | 0.1% |
| `lm_to_dit_proj` | 2 | 2.10M | 0.1% |
| `res_to_dit_proj` | 2 | 2.10M | 0.1% |
| `stop_head` | 1 | 4.10K | 0.0% |

### Repeated transformer stacks

| Stack | Layers |
| --- | ---: |
| `base_lm.layers` | 28 |
| `feat_decoder.estimator.decoder.layers` | 12 |
| `feat_encoder.encoder.layers` | 12 |
| `residual_lm.layers` | 8 |

### Tensor shapes (layer index collapsed to N)

| Tensor | dtype | Shape |
| --- | --- | --- |
| `base_lm.embed_tokens.weight` | BF16 | 73448 × 2048 |
| `base_lm.layers.N.input_layernorm.weight` | BF16 | 2048 |
| `base_lm.layers.N.mlp.down_proj.weight` | BF16 | 2048 × 6144 |
| `base_lm.layers.N.mlp.gate_proj.weight` | BF16 | 6144 × 2048 |
| `base_lm.layers.N.mlp.up_proj.weight` | BF16 | 6144 × 2048 |
| `base_lm.layers.N.post_attention_layernorm.weight` | BF16 | 2048 |
| `base_lm.layers.N.self_attn.k_proj.weight` | BF16 | 256 × 2048 |
| `base_lm.layers.N.self_attn.o_proj.weight` | BF16 | 2048 × 2048 |
| `base_lm.layers.N.self_attn.q_proj.weight` | BF16 | 2048 × 2048 |
| `base_lm.layers.N.self_attn.v_proj.weight` | BF16 | 256 × 2048 |
| `base_lm.norm.weight` | BF16 | 2048 |
| `enc_to_lm_proj.bias` | BF16 | 2048 |
| `enc_to_lm_proj.weight` | BF16 | 2048 × 1024 |
| `feat_decoder.estimator.cond_proj.bias` | BF16 | 1024 |
| `feat_decoder.estimator.cond_proj.weight` | BF16 | 1024 × 64 |
| `feat_decoder.estimator.decoder.layers.N.input_layernorm.weight` | BF16 | 1024 |
| `feat_decoder.estimator.decoder.layers.N.mlp.down_proj.weight` | BF16 | 1024 × 4096 |
| `feat_decoder.estimator.decoder.layers.N.mlp.gate_proj.weight` | BF16 | 4096 × 1024 |
| `feat_decoder.estimator.decoder.layers.N.mlp.up_proj.weight` | BF16 | 4096 × 1024 |
| `feat_decoder.estimator.decoder.layers.N.post_attention_layernorm.weight` | BF16 | 1024 |
| `feat_decoder.estimator.decoder.layers.N.self_attn.k_proj.weight` | BF16 | 256 × 1024 |
| `feat_decoder.estimator.decoder.layers.N.self_attn.o_proj.weight` | BF16 | 1024 × 2048 |
| `feat_decoder.estimator.decoder.layers.N.self_attn.q_proj.weight` | BF16 | 2048 × 1024 |
| `feat_decoder.estimator.decoder.layers.N.self_attn.v_proj.weight` | BF16 | 256 × 1024 |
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
| `feat_encoder.encoder.layers.N.self_attn.k_proj.weight` | BF16 | 256 × 1024 |
| `feat_encoder.encoder.layers.N.self_attn.o_proj.weight` | BF16 | 1024 × 2048 |
| `feat_encoder.encoder.layers.N.self_attn.q_proj.weight` | BF16 | 2048 × 1024 |
| `feat_encoder.encoder.layers.N.self_attn.v_proj.weight` | BF16 | 256 × 1024 |
| `feat_encoder.encoder.norm.weight` | BF16 | 1024 |
| `feat_encoder.in_proj.bias` | BF16 | 1024 |
| `feat_encoder.in_proj.weight` | BF16 | 1024 × 64 |
| `feat_encoder.special_token` | BF16 | 1 × 1 × 1 × 1024 |
| `fsq_layer.in_proj.bias` | BF16 | 512 |
| `fsq_layer.in_proj.weight` | BF16 | 512 × 2048 |
| `fsq_layer.out_proj.bias` | BF16 | 2048 |
| `fsq_layer.out_proj.weight` | BF16 | 2048 × 512 |
| `fusion_concat_proj.bias` | BF16 | 2048 |
| `fusion_concat_proj.weight` | BF16 | 2048 × 4096 |
| `lm_to_dit_proj.bias` | BF16 | 1024 |
| `lm_to_dit_proj.weight` | BF16 | 1024 × 2048 |
| `res_to_dit_proj.bias` | BF16 | 1024 |
| `res_to_dit_proj.weight` | BF16 | 1024 × 2048 |
| `residual_lm.layers.N.input_layernorm.weight` | BF16 | 2048 |
| `residual_lm.layers.N.mlp.down_proj.weight` | BF16 | 2048 × 6144 |
| `residual_lm.layers.N.mlp.gate_proj.weight` | BF16 | 6144 × 2048 |
| `residual_lm.layers.N.mlp.up_proj.weight` | BF16 | 6144 × 2048 |
| `residual_lm.layers.N.post_attention_layernorm.weight` | BF16 | 2048 |
| `residual_lm.layers.N.self_attn.k_proj.weight` | BF16 | 256 × 2048 |
| `residual_lm.layers.N.self_attn.o_proj.weight` | BF16 | 2048 × 2048 |
| `residual_lm.layers.N.self_attn.q_proj.weight` | BF16 | 2048 × 2048 |
| `residual_lm.layers.N.self_attn.v_proj.weight` | BF16 | 256 × 2048 |
| `residual_lm.norm.weight` | BF16 | 2048 |
| `stop_head.weight` | BF16 | 2 × 2048 |
| `stop_proj.bias` | BF16 | 2048 |
| `stop_proj.weight` | BF16 | 2048 × 2048 |


## `audiovae.pth`

- Format: **pytorch-zip**, 312 tensors, file 376,951,122 bytes, header 56,324 bytes (header SHA-256 `851966a265d913b1…`)
- Parameters: **94.21M** (94,213,957); dtypes: float32 94.21M, int32 3
- REA evidence id: `ev_9c8c1590d3643fd74197a182b3bce4f39a2e051aaf186595a5a445896f663d7f`

### Top-level modules

| Module | Tensors | Parameters | Share |
| --- | ---: | ---: | ---: |
| `state_dict` | 312 | 94.21M | 100.0% |

### Tensor shapes (layer index collapsed to N)

| Tensor | dtype | Shape |
| --- | --- | --- |
| `state_dict.encoder.fc_mu.bias` | float32 | 64 |
| `state_dict.encoder.fc_mu.weight_g` | float32 | 64 × 1 × 1 |
| `state_dict.encoder.fc_mu.weight_v` | float32 | 64 × 2048 × 3 |
| `state_dict.encoder.fc_logvar.bias` | float32 | 64 |
| `state_dict.encoder.fc_logvar.weight_g` | float32 | 64 × 1 × 1 |
| `state_dict.encoder.fc_logvar.weight_v` | float32 | 64 × 2048 × 3 |
| `state_dict.encoder.block.N.bias` | float32 | 128 |
| `state_dict.encoder.block.N.weight_g` | float32 | 128 × 1 × 1 |
| `state_dict.encoder.block.N.weight_v` | float32 | 128 × 1 × 7 |
| `state_dict.encoder.block.N.block.N.block.N.alpha` | float32 | 1 × 128 × 1 |
| `state_dict.encoder.block.N.block.N.block.N.bias` | float32 | 128 |
| `state_dict.encoder.block.N.block.N.block.N.weight_g` | float32 | 128 × 1 × 1 |
| `state_dict.encoder.block.N.block.N.block.N.weight_v` | float32 | 128 × 1 × 7 |
| `state_dict.encoder.block.N.block.N.alpha` | float32 | 1 × 128 × 1 |
| `state_dict.encoder.block.N.block.N.bias` | float32 | 256 |
| `state_dict.encoder.block.N.block.N.weight_g` | float32 | 256 × 1 × 1 |
| `state_dict.encoder.block.N.block.N.weight_v` | float32 | 256 × 128 × 4 |
| `state_dict.decoder.sr_bin_boundaries` | int32 | 3 |
| `state_dict.decoder.model.N.bias` | float32 | 64 |
| `state_dict.decoder.model.N.weight_g` | float32 | 64 × 1 × 1 |
| `state_dict.decoder.model.N.weight_v` | float32 | 64 × 1 × 7 |
| `state_dict.decoder.model.N.block.N.alpha` | float32 | 1 × 2048 × 1 |
| `state_dict.decoder.model.N.block.N.bias` | float32 | 1024 |
| `state_dict.decoder.model.N.block.N.weight_g` | float32 | 2048 × 1 × 1 |
| `state_dict.decoder.model.N.block.N.weight_v` | float32 | 2048 × 1024 × 16 |
| `state_dict.decoder.model.N.block.N.block.N.alpha` | float32 | 1 × 1024 × 1 |
| `state_dict.decoder.model.N.block.N.block.N.bias` | float32 | 1024 |
| `state_dict.decoder.model.N.block.N.block.N.weight_g` | float32 | 1024 × 1 × 1 |
| `state_dict.decoder.model.N.block.N.block.N.weight_v` | float32 | 1024 × 1 × 7 |
| `state_dict.decoder.model.N.alpha` | float32 | 1 × 32 × 1 |
| `state_dict.decoder.sr_cond_model.N.scale_embed.weight` | float32 | 4 × 2048 |
| `state_dict.decoder.sr_cond_model.N.bias_embed.weight` | float32 | 4 × 2048 |

