use std::sync::Arc;

use candle_core::{Context, DType, Device, Result, Tensor, D};
use candle_nn::{Conv2d, Conv2dConfig, Embedding, LayerNorm, Module};
use mistralrs_quant::{Convolution, QuantMethod, ShardedVarBuilder};

use crate::{
    attention::AttentionMask,
    layers::{self, conv2d, embedding, layer_norm, Activation, MatMul},
};

use super::config::{Config, VisionConfig};

struct VisionEmbeddings {
    patch_embedding: Conv2d,
    position_embedding: Embedding,
    num_grid_per_side: usize,
}

impl VisionEmbeddings {
    fn new(cfg: &VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let patch_embedding = conv2d(
            cfg.num_channels,
            cfg.hidden_size,
            cfg.patch_size,
            Conv2dConfig {
                stride: cfg.patch_size,
                ..Default::default()
            },
            vb.pp("patch_embedding"),
        )?;
        let num_grid_per_side = cfg.image_size / cfg.patch_size;
        let num_positions = num_grid_per_side.pow(2);
        let position_embedding = embedding(
            num_positions,
            cfg.hidden_size,
            vb.pp("position_embedding"),
            &None,
        )?;
        Ok(Self {
            patch_embedding,
            position_embedding,
            num_grid_per_side,
        })
    }

    fn linspace_points(&self, steps: usize) -> Vec<f32> {
        if steps == 1 {
            return vec![0.0];
        }
        let max_val = (self.num_grid_per_side - 1) as f32;
        let step = max_val / (steps.saturating_sub(1)) as f32;
        (0..steps).map(|i| i as f32 * step).collect()
    }

    fn interpolate_pos_embed(&self, grid_thw: &Tensor) -> Result<Tensor> {
        let device = self.position_embedding.embeddings().device();
        let dtype = self.position_embedding.embeddings().dtype();
        let grid = grid_thw.to_vec2::<u32>()?;

        let mut idx_lists: [Vec<i64>; 4] = Default::default();
        let mut weight_lists: [Vec<f32>; 4] = Default::default();
        let mut hw_lengths = Vec::with_capacity(grid.len());

        for g in &grid {
            let h = g[1] as usize;
            let w = g[2] as usize;
            hw_lengths.push(h * w);

            let h_vals = self.linspace_points(h);
            let w_vals = self.linspace_points(w);

            let h_floor: Vec<usize> = h_vals.iter().map(|v| v.floor() as usize).collect();
            let w_floor: Vec<usize> = w_vals.iter().map(|v| v.floor() as usize).collect();
            let h_ceil: Vec<usize> = h_vals
                .iter()
                .map(|v| (v.ceil() as usize).min(self.num_grid_per_side - 1))
                .collect();
            let w_ceil: Vec<usize> = w_vals
                .iter()
                .map(|v| (v.ceil() as usize).min(self.num_grid_per_side - 1))
                .collect();
            let dh: Vec<f32> = h_vals
                .iter()
                .zip(&h_floor)
                .map(|(v, f)| v - *f as f32)
                .collect();
            let dw: Vec<f32> = w_vals
                .iter()
                .zip(&w_floor)
                .map(|(v, f)| v - *f as f32)
                .collect();

            for ((&hf, &hc), &dh_val) in h_floor.iter().zip(&h_ceil).zip(&dh) {
                for ((&wf, &wc), &dw_val) in w_floor.iter().zip(&w_ceil).zip(&dw) {
                    let idx00 = (hf * self.num_grid_per_side + wf) as i64;
                    let idx01 = (hf * self.num_grid_per_side + wc) as i64;
                    let idx10 = (hc * self.num_grid_per_side + wf) as i64;
                    let idx11 = (hc * self.num_grid_per_side + wc) as i64;

                    idx_lists[0].push(idx00);
                    idx_lists[1].push(idx01);
                    idx_lists[2].push(idx10);
                    idx_lists[3].push(idx11);

                    weight_lists[0].push((1.0 - dh_val) * (1.0 - dw_val));
                    weight_lists[1].push((1.0 - dh_val) * dw_val);
                    weight_lists[2].push(dh_val * (1.0 - dw_val));
                    weight_lists[3].push(dh_val * dw_val);
                }
            }
        }

        let idx_tensor = Tensor::stack(
            &idx_lists
                .iter()
                .map(|idxs| Tensor::from_vec(idxs.clone(), (idxs.len(),), device))
                .collect::<Result<Vec<_>>>()?,
            0,
        )?;
        let weight_tensor = Tensor::stack(
            &weight_lists
                .iter()
                .map(|weights| Tensor::from_vec(weights.clone(), (weights.len(),), device))
                .collect::<Result<Vec<_>>>()?,
            0,
        )?
        .to_dtype(dtype)?;

        let pos_embeds = self.position_embedding.forward(&idx_tensor)?;
        let pos_embeds = pos_embeds.broadcast_mul(&weight_tensor.unsqueeze(D::Minus1)?)?;
        let pos_embeds = pos_embeds.sum(0)?;

        let mut splits = Vec::with_capacity(hw_lengths.len());
        let mut start = 0;
        for len in hw_lengths {
            splits.push(pos_embeds.narrow(0, start, len)?);
            start += len;
        }

        let mut repeated = Vec::with_capacity(grid.len());
        for (pos_embed, g) in splits.into_iter().zip(&grid) {
            let t = g[0] as usize;
            repeated.push(pos_embed.repeat((t, 1))?);
        }

        Tensor::cat(&repeated, 0)
    }

    fn forward(&self, pixel_values: &Tensor, grid_thw: &Tensor) -> Result<Tensor> {
        let target_dtype = self.position_embedding.embeddings().dtype();
        let pixel_values = if pixel_values.dtype() != target_dtype {
            pixel_values.to_dtype(target_dtype)?
        } else {
            pixel_values.clone()
        };
        let patch_embeds = Convolution.forward_2d(&self.patch_embedding, &pixel_values)?;
        let embeddings = patch_embeds.flatten_from(2)?.squeeze(2)?;
        let embeddings = if embeddings.dtype() != target_dtype {
            embeddings.to_dtype(target_dtype)?
        } else {
            embeddings
        };
        let pos_embeds = self.interpolate_pos_embed(grid_thw)?;
        let pos_embeds = if pos_embeds.dtype() != target_dtype {
            pos_embeds.to_dtype(target_dtype)?
        } else {
            pos_embeds
        };
        embeddings
            .broadcast_add(&pos_embeds)
            .context("paddleocr_vl vision embeddings + pos_embeds")
    }
}

fn rotate_half(xs: &Tensor) -> Result<Tensor> {
    let last_dim = xs.dim(D::Minus1)?;
    let xs1 = xs.narrow(D::Minus1, 0, last_dim / 2)?;
    let xs2 = xs.narrow(D::Minus1, last_dim / 2, last_dim - last_dim / 2)?;
    Tensor::cat(&[&xs2.neg()?, &xs1], D::Minus1)
}

fn apply_rotary_pos_emb_vision(q: &Tensor, k: &Tensor, freqs: &Tensor) -> Result<(Tensor, Tensor)> {
    let cos = freqs.cos()?.unsqueeze(2)?;
    let sin = freqs.sin()?.unsqueeze(2)?;
    let q_base = q
        .to_dtype(DType::F32)?
        .broadcast_mul(&cos)
        .context("paddleocr_vl vision q * cos")?;
    let q_rot = rotate_half(&q.to_dtype(DType::F32)?)?
        .broadcast_mul(&sin)
        .context("paddleocr_vl vision rotate_half(q) * sin")?;
    let q_embed = (q_base + q_rot)
        .context("paddleocr_vl vision rotary q add")?
        .to_dtype(q.dtype())?;
    let k_base = k
        .to_dtype(DType::F32)?
        .broadcast_mul(&cos)
        .context("paddleocr_vl vision k * cos")?;
    let k_rot = rotate_half(&k.to_dtype(DType::F32)?)?
        .broadcast_mul(&sin)
        .context("paddleocr_vl vision rotate_half(k) * sin")?;
    let k_embed = (k_base + k_rot)
        .context("paddleocr_vl vision rotary k add")?
        .to_dtype(k.dtype())?;
    Ok((q_embed, k_embed))
}

struct SiglipRotaryEmbedding {
    inv_freq: Tensor,
}

impl SiglipRotaryEmbedding {
    const THETA: f32 = 10000.;

    fn new(dim: usize, device: &Device) -> Result<Self> {
        let inv_freq = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / Self::THETA.powf(i as f32 / dim as f32))
            .collect::<Vec<_>>();
        Ok(Self {
            inv_freq: Tensor::from_vec(inv_freq.clone(), (inv_freq.len(),), device)?,
        })
    }

    fn make_embeds(&self, seqlen: usize) -> Result<Tensor> {
        let seq = Tensor::arange(0f32, seqlen as f32, self.inv_freq.device())?;
        seq.unsqueeze(1)?
            .broadcast_matmul(&self.inv_freq.unsqueeze(0)?)
    }
}

struct VisionAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    out_proj: Arc<dyn QuantMethod>,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl VisionAttention {
    fn new(cfg: &VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let q_proj =
            mistralrs_quant::linear(cfg.hidden_size, cfg.hidden_size, &None, vb.pp("q_proj"))?;
        let k_proj =
            mistralrs_quant::linear(cfg.hidden_size, cfg.hidden_size, &None, vb.pp("k_proj"))?;
        let v_proj =
            mistralrs_quant::linear(cfg.hidden_size, cfg.hidden_size, &None, vb.pp("v_proj"))?;
        let out_proj =
            mistralrs_quant::linear(cfg.hidden_size, cfg.hidden_size, &None, vb.pp("out_proj"))?;
        let head_dim = cfg.hidden_size / cfg.num_attention_heads;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            num_heads: cfg.num_attention_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        rotary_pos_emb: &Tensor,
    ) -> Result<Tensor> {
        let (bsz, seq_len, hidden_size) = xs.dims3()?;
        let original_dtype = xs.dtype();

        let mut q = self.q_proj.forward(xs)?;
        let mut k = self.k_proj.forward(xs)?;
        let mut v = self.v_proj.forward(xs)?;

        q = q.reshape((bsz, seq_len, self.num_heads, self.head_dim))?;
        k = k.reshape((bsz, seq_len, self.num_heads, self.head_dim))?;
        v = v
            .reshape((bsz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;

        let (q, k) = apply_rotary_pos_emb_vision(&q, &k, rotary_pos_emb)?;
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.contiguous()?;

        let att = {
            let k_t = k.transpose(2, 3)?.contiguous()?;
            let mut att = (MatMul.matmul(&q, &k_t)? * self.scale)?;
            att = match attention_mask {
                AttentionMask::Custom(mask) => att.broadcast_add(&mask.to_dtype(att.dtype())?)?,
                _ => att,
            };
            att = candle_nn::ops::softmax_last_dim(&att)?;
            MatMul
                .matmul(&att, &v)?
                .transpose(1, 2)?
                .reshape((bsz, seq_len, hidden_size))?
                .to_dtype(xs.dtype())?
        };

        self.out_proj.forward(&att)?.to_dtype(original_dtype)
    }
}

struct VisionMlp {
    fc1: Arc<dyn QuantMethod>,
    fc2: Arc<dyn QuantMethod>,
    act: Activation,
}

impl VisionMlp {
    fn new(cfg: &VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            fc1: mistralrs_quant::linear(
                cfg.hidden_size,
                cfg.intermediate_size,
                &None,
                vb.pp("fc1"),
            )?,
            fc2: mistralrs_quant::linear(
                cfg.intermediate_size,
                cfg.hidden_size,
                &None,
                vb.pp("fc2"),
            )?,
            act: cfg.hidden_act,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let original_dtype = xs.dtype();
        let xs = self.fc1.forward(xs)?;
        self.fc2
            .forward(&self.act.forward(&xs)?)?
            .to_dtype(original_dtype)
    }
}

struct VisionBlock {
    layer_norm1: LayerNorm,
    self_attn: VisionAttention,
    layer_norm2: LayerNorm,
    mlp: VisionMlp,
}

impl VisionBlock {
    fn new(cfg: &VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            layer_norm1: layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("layer_norm1"))?,
            self_attn: VisionAttention::new(cfg, vb.pp("self_attn"))?,
            layer_norm2: layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("layer_norm2"))?,
            mlp: VisionMlp::new(cfg, vb.pp("mlp"))?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: &AttentionMask,
        rotary_pos_emb: &Tensor,
    ) -> Result<Tensor> {
        let residual_dtype = xs.dtype();

        let attn_in = self.layer_norm1.forward(xs)?;
        let attn_out = self
            .self_attn
            .forward(&attn_in, attention_mask, rotary_pos_emb)?;
        let attn_out = if attn_out.dtype() != residual_dtype {
            attn_out.to_dtype(residual_dtype)?
        } else {
            attn_out
        };
        let xs = (xs + attn_out).context("paddleocr_vl vision residual + attn_out")?;

        let mlp_in = self.layer_norm2.forward(&xs)?;
        let mlp_out = self.mlp.forward(&mlp_in)?;
        let mlp_out = if mlp_out.dtype() != residual_dtype {
            mlp_out.to_dtype(residual_dtype)?
        } else {
            mlp_out
        };
        (&xs + mlp_out).context("paddleocr_vl vision residual + mlp_out")
    }
}

struct Projector {
    pre_norm: LayerNorm,
    linear_1: candle_nn::Linear,
    linear_2: candle_nn::Linear,
    merge_size: usize,
    hidden_size: usize,
}

impl Projector {
    fn new(cfg: &Config, vb: ShardedVarBuilder) -> Result<Self> {
        let merge_size = cfg.vision_config.spatial_merge_size;
        let hidden_size = cfg.vision_config.hidden_size * merge_size * merge_size;
        Ok(Self {
            pre_norm: layer_norm(cfg.vision_config.hidden_size, 1e-5, vb.pp("pre_norm"))?,
            linear_1: layers::linear(hidden_size, hidden_size, vb.pp("linear_1"))?,
            linear_2: layers::linear(hidden_size, cfg.hidden_size, vb.pp("linear_2"))?,
            merge_size,
            hidden_size,
        })
    }

    fn forward(&self, image_features: &Tensor, image_grid_thw: &Tensor) -> Result<Tensor> {
        let grids = image_grid_thw.to_vec2::<u32>()?;
        let mut outputs = Vec::with_capacity(grids.len());
        let mut start = 0usize;

        for grid in grids {
            let t = grid[0] as usize;
            let h = grid[1] as usize;
            let w = grid[2] as usize;
            let seq = t * h * w;
            let image = image_features.narrow(0, start, seq)?;
            start += seq;

            let image = self.pre_norm.forward(&image.unsqueeze(0)?)?.squeeze(0)?;
            let feature_dim = image.dim(1)?;
            let image = image.reshape(&[
                t,
                h / self.merge_size,
                self.merge_size,
                w / self.merge_size,
                self.merge_size,
                feature_dim,
            ])?;
            let image = image.permute((0, 1, 3, 2, 4, 5))?.reshape((
                t * (h / self.merge_size) * (w / self.merge_size),
                self.hidden_size,
            ))?;
            let image = image.apply(&self.linear_1)?.gelu()?.apply(&self.linear_2)?;
            outputs.push(image);
        }

        Tensor::cat(&outputs, 0)
    }
}

pub struct PaddleOCRVLVisionModel {
    embeddings: VisionEmbeddings,
    blocks: Vec<VisionBlock>,
    post_layernorm: LayerNorm,
    projector: Projector,
    rotary_pos_emb: SiglipRotaryEmbedding,
}

impl PaddleOCRVLVisionModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        _comm: &Arc<mistralrs_quant::Comm>,
    ) -> Result<Self> {
        let vision_vb = vb.pp("visual").pp("vision_model");
        let mut blocks = Vec::with_capacity(cfg.vision_config.num_hidden_layers);
        for i in 0..cfg.vision_config.num_hidden_layers {
            blocks.push(VisionBlock::new(
                &cfg.vision_config,
                vision_vb.pp("encoder").pp("layers").pp(i.to_string()),
            )?);
        }
        let head_dim = cfg.vision_config.hidden_size / cfg.vision_config.num_attention_heads;
        Ok(Self {
            embeddings: VisionEmbeddings::new(&cfg.vision_config, vision_vb.pp("embeddings"))?,
            blocks,
            post_layernorm: layer_norm(
                cfg.vision_config.hidden_size,
                cfg.vision_config.layer_norm_eps,
                vision_vb.pp("post_layernorm"),
            )?,
            projector: Projector::new(cfg, vb.pp("mlp_AR"))?,
            rotary_pos_emb: SiglipRotaryEmbedding::new(head_dim / 2, vb.device())?,
        })
    }

    fn rot_pos_emb(&self, grid_thw: &Tensor) -> Result<Tensor> {
        let device = self.rotary_pos_emb.inv_freq.device();
        let grid = grid_thw.to_vec2::<u32>()?;
        let max_hw = grid
            .iter()
            .flat_map(|v| v[1..3].iter())
            .copied()
            .max()
            .unwrap_or(0) as usize;
        let freq_table = self.rotary_pos_emb.make_embeds(max_hw)?;

        let mut coords: Vec<(i64, i64)> = Vec::new();
        for g in &grid {
            let t = g[0] as usize;
            let h = g[1] as usize;
            let w = g[2] as usize;
            for _ in 0..t {
                for row in 0..h {
                    for col in 0..w {
                        coords.push((row as i64, col as i64));
                    }
                }
            }
        }

        let h_ids = Tensor::from_vec(
            coords.iter().map(|(h, _)| *h).collect::<Vec<_>>(),
            (coords.len(),),
            device,
        )?;
        let w_ids = Tensor::from_vec(
            coords.iter().map(|(_, w)| *w).collect::<Vec<_>>(),
            (coords.len(),),
            device,
        )?;
        let pos_ids = Tensor::stack(&[h_ids, w_ids], 1)?;

        let gathered = freq_table
            .index_select(&pos_ids.flatten_all()?, 0)?
            .reshape((pos_ids.dim(0)?, pos_ids.dim(1)?, ()))?
            .flatten_from(1)?;
        gathered.unsqueeze(1)?.repeat((1, 1, 2))?.squeeze(1)
    }

    pub fn forward(&self, pixel_values: &Tensor, grid_thw: &Tensor) -> Result<Tensor> {
        let mut xs = self
            .embeddings
            .forward(pixel_values, grid_thw)?
            .unsqueeze(0)?;
        let rotary_pos_emb = self.rot_pos_emb(grid_thw)?.unsqueeze(0)?;

        let grid_data = grid_thw.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
        let cu_seqlens = grid_data
            .iter()
            .scan(0usize, |state, row| {
                let len = row[0] as usize * row[1] as usize * row[2] as usize;
                let start = *state;
                *state += len;
                Some((start, *state))
            })
            .collect::<Vec<_>>();
        let seq_len = xs.dim(1)?;
        let attention_mask = match cu_seqlens.as_slice() {
            [(0, len)] if *len == seq_len => None,
            _ => {
                let mut mask = Tensor::full(f32::MIN, (1, 1, seq_len, seq_len), xs.device())?
                    .to_dtype(xs.dtype())?;
                for (start, end) in cu_seqlens {
                    mask = mask.slice_assign(
                        &[0..1, 0..1, start..end, start..end],
                        &Tensor::zeros((1, 1, end - start, end - start), xs.dtype(), xs.device())?,
                    )?;
                }
                Some(mask)
            }
        };

        for block in &self.blocks {
            xs = block.forward(
                &xs,
                &match &attention_mask {
                    Some(mask) => AttentionMask::Custom(mask.clone()),
                    None => AttentionMask::None,
                },
                &rotary_pos_emb,
            )?;
        }

        let xs = self.post_layernorm.forward(&xs)?.squeeze(0)?;
        self.projector.forward(&xs, grid_thw)
    }
}
