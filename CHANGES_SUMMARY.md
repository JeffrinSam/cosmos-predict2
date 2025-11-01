# Quick Reference: Code Changes for RTX 5090 Support

## Summary

**Total Files Modified**: 6  
**Total Lines Changed**: ~150 lines added/modified  
**Main Fixes**: Flash-attention compatibility + Memory optimizations

---

## 1. Flash-Attention Fix (2 files)

### File 1: `cosmos_predict2/_src/reason1/networks/qwen2_5_vl.py`

**Add after line 67** (after `flash_attn_varlen_func = None`):

```python
# Check if flash_attn is available and if GPU supports it
# RTX 5090 (Blackwell, compute capability 12.0) doesn't support flash-attn
import torch
_flash_attn_supported = False
if is_flash_attn_2_available():
    try:
        # Try to check compute capability
        if torch.cuda.is_available():
            compute_cap = torch.cuda.get_device_capability(0)
            compute_cap_major = compute_cap[0] * 10 + compute_cap[1]  # e.g., 12.0 -> 120
            # Flash-attn only supports up to compute capability 11.0 (SM110)
            # RTX 5090 has compute capability 12.0 (SM120) which is not supported
            if compute_cap_major <= 110:
                _flash_attn_supported = True
            else:
                print(f"[WARNING] Flash-attn does not support compute capability {compute_cap[0]}.{compute_cap[1]} (SM{compute_cap_major}). Using SDPA fallback.")
        else:
            _flash_attn_supported = True  # Assume supported if no CUDA
    except Exception as e:
        print(f"[WARNING] Could not check GPU compute capability: {e}. Assuming flash-attn is available.")
        _flash_attn_supported = True
else:
    print("[WARNING] flash_attn_2 not available. Will use SDPA fallback.")

# Only assert if flash-attn is needed and not supported
# For Blackwell GPUs, we'll use SDPA instead
if not _flash_attn_supported and not is_flash_attn_2_available():
    print("[WARNING] Using SDPA attention instead of flash-attention_2 for this GPU.")
```

---

### File 2: `cosmos_predict2/_src/reason1/models/vlm_qwen.py`

**Add at start of `build_model` method** (around line 59, before model instantiation):

```python
def build_model(self, model_config):
    # Check if GPU has compute capability > 11.0 (Blackwell RTX 5090)
    # Flash-attn doesn't support compute capability 12.0, so use SDPA instead
    if torch.cuda.is_available():
        try:
            compute_cap = torch.cuda.get_device_capability(0)
            compute_cap_major = compute_cap[0] * 10 + compute_cap[1]  # e.g., 12.0 -> 120
            if compute_cap_major > 110:  # Blackwell and newer
                if model_config._attn_implementation == "flash_attention_2":
                    log.warning(f"GPU has compute capability {compute_cap[0]}.{compute_cap[1]} (SM{compute_cap_major}). Flash-attn doesn't support it. Switching to SDPA.")
                    model_config._attn_implementation = "sdpa"
                    if hasattr(model_config, "vision_config") and hasattr(model_config.vision_config, "_attn_implementation"):
                        model_config.vision_config._attn_implementation = "sdpa"
        except Exception as e:
            log.warning(f"Could not check GPU compute capability: {e}. Using default attention implementation.")
    
    # ... rest of method continues as before
```

---

## 2. Memory Optimizations (4 files)

### File 3: `cosmos_predict2/_src/predict2/inference/video2world.py`

**Add after line 494** (after `logger.info(f"GPU memory usage after getting data_batch: {mem_bytes / (1024**3):.2f} GB")`):

```python
# Aggressive memory optimization: offload text encoder to CPU after embeddings are computed
import gc
if hasattr(self.model, 'text_encoder') and self.model.text_encoder is not None:
    try:
        if hasattr(self.model.text_encoder, 'model'):
            logger.info("Offloading text encoder to CPU to free GPU memory for encoding...")
            self.model.text_encoder.model = self.model.text_encoder.model.cpu()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            logger.info("Text encoder moved to CPU, GPU memory freed")
    except Exception as e:
        logger.warning(f"Could not offload text encoder: {e}")

# Aggressive memory optimization before generation
gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()
```

---

### File 4: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`

**Modify `get_data_and_condition` method** (around line 604):

**Replace**:
```python
# Latent state
raw_state = data_batch[self.input_image_key if is_image_batch else self.input_data_key]
latent_state = self.encode(raw_state).contiguous().float()
```

**With**:
```python
# Latent state
raw_state = data_batch[self.input_image_key if is_image_batch else self.input_data_key]

# Aggressive memory optimization: temporarily offload text encoder to CPU during encoding
import gc
import torch
text_encoder_model_on_cpu = False

# Try to move text encoder model to CPU temporarily to free GPU memory for encoding
# Text embeddings are already computed, so we can safely move the model
if hasattr(self, 'text_encoder') and self.text_encoder is not None:
    try:
        if hasattr(self.text_encoder, 'model'):
            model_params = next(self.text_encoder.model.parameters(), None)
            if model_params is not None and model_params.is_cuda:
                # Move text encoder model to CPU temporarily (embeddings already computed)
                self.text_encoder.model = self.text_encoder.model.cpu()
                text_encoder_model_on_cpu = True
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
    except Exception:
        pass  # If moving fails, continue anyway

gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()

latent_state = self.encode(raw_state).contiguous().float()

# Move text encoder model back to GPU after encoding (needed for velocity function)
if text_encoder_model_on_cpu and hasattr(self, 'text_encoder') and self.text_encoder is not None:
    try:
        if hasattr(self.text_encoder, 'model'):
            self.text_encoder.model = self.text_encoder.model.cuda()
            gc.collect()
            torch.cuda.empty_cache()
    except Exception:
        pass

# Final cleanup
gc.collect()
torch.cuda.empty_cache()
```

**Also modify `encode` method** (around line 775):

**Replace**:
```python
@torch.no_grad()
def encode(self, state: torch.Tensor) -> torch.Tensor:
    return self.tokenizer.encode(state)
```

**With**:
```python
@torch.no_grad()
def encode(self, state: torch.Tensor) -> torch.Tensor:
    # Aggressive memory optimization for RTX 5090 (32GB constraint)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.ipc_collect()  # Clean up inter-process caches
    
    # Ensure encoder cache is cleared
    if hasattr(self.tokenizer, 'clear_cache'):
        self.tokenizer.clear_cache()
    if hasattr(self.tokenizer, 'model') and hasattr(self.tokenizer.model, 'clear_cache'):
        self.tokenizer.model.clear_cache()
    if hasattr(self.tokenizer, 'model') and hasattr(self.tokenizer.model, 'model') and hasattr(self.tokenizer.model.model, 'clear_cache'):
        self.tokenizer.model.model.clear_cache()
    
    # Encode with explicit cache clearing
    result = self.tokenizer.encode(state)
    
    # Aggressive cleanup after encoding
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return result
```

---

### File 5: `cosmos_predict2/_src/predict2/tokenizers/wan2pt1.py`

**Modify `Wan2pt1VAEInterface.encode` method** (around line 872):

**Replace**:
```python
def encode(self, state: torch.Tensor) -> torch.Tensor:
    latents = self.model.encode(state, clear_encoder_cache=not self.keep_encoder_cache)
```

**With**:
```python
def encode(self, state: torch.Tensor) -> torch.Tensor:
    # Force encoder cache clearing for memory optimization
    torch.cuda.empty_cache()
    if hasattr(self.model, 'model') and hasattr(self.model.model, 'clear_cache'):
        self.model.model.clear_cache()
    # Always clear encoder cache for memory-constrained GPUs
    latents = self.model.encode(state, clear_encoder_cache=True)
    torch.cuda.empty_cache()
```

**Modify `Wan2pt1VAE.encode` method** (around line 500):

**Add after line 503**:
```python
# Aggressive memory optimization: clear cache before encoding
torch.cuda.empty_cache()

# cache
import gc
```

**Modify the loop** (around line 510-520):

**Replace**:
```python
for i in range(iter_):
    self._enc_conv_idx = [0]
    if i == 0:
        out = self._i0_encode(x)
    else:
        out_ = self.encoder(...)
        out = torch.cat([out, out_], 2)
```

**With**:
```python
for i in range(iter_):
    self._enc_conv_idx = [0]
    if i == 0:
        out = self._i0_encode(x)
    else:
        # Clear cache before each iteration
        if i > 1:
            gc.collect()
            torch.cuda.empty_cache()
        
        out_ = self.encoder(...)
        out = torch.cat([out, out_], 2)
        
        # Delete intermediate tensor immediately
        del out_
        # Clear cache between iterations to reduce peak memory
        if i % 1 == 0:  # Clear every iteration
            gc.collect()
            torch.cuda.empty_cache()
```

**Add after line 526** (after `mu, log_var = self.conv1(out).chunk(2, dim=1)`):

```python
# Delete intermediate tensors immediately
del out, log_var
torch.cuda.empty_cache()
```

**Add before final return** (around line 541):

```python
if clear_encoder_cache:
    self.clear_cache()
torch.cuda.empty_cache()
```

---

### File 6: `cosmos_predict2/inference.py`

**Modify `generate` method** (around line 83):

**Add before `video: torch.Tensor = self.pipe.generate_vid2world(`**:
```python
# Clear cache before generating to free up memory
torch.cuda.empty_cache()
```

**Add after `video: torch.Tensor = self.pipe.generate_vid2world(...)`**:
```python
# Clear cache after generation to free up memory
torch.cuda.empty_cache()
```

---

## Environment Variable

**Add to command or environment**:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

---

## Testing

```bash
# With optimizations
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python examples/inference.py assets/base/image2world.json outputs/image2world \
    --disable-guardrails --offload-guardrail-models
```

---

## Expected Output

You should see:
```
[WARNING] GPU has compute capability 12.0 (SM120). Flash-attn doesn't support it. Switching to SDPA.
[INFO] Offloading text encoder to CPU to free GPU memory for encoding...
[INFO] Text encoder moved to CPU, GPU memory freed
Generating samples: ...
```

---

## Quick Checklist

- [ ] Added flash-attn detection in `qwen2_5_vl.py`
- [ ] Added attention override in `vlm_qwen.py`
- [ ] Added text encoder offloading in `video2world.py`
- [ ] Added text encoder offloading in `text2world_model_rectified_flow.py`
- [ ] Enhanced encode method in `text2world_model_rectified_flow.py`
- [ ] Modified tokenizer encode methods in `wan2pt1.py`
- [ ] Added cache clearing in `inference.py`
- [ ] Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

---

**See `RTX5090_OPTIMIZATION_DOCUMENTATION.md` for detailed explanations.**

