import contextlib
import torch
STRIDE=5
RAW_ACTION_DIM=25
def amp_dtype(training=False):
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False):return torch.bfloat16
    return torch.float32 if training else torch.float16
def autocast(dtype):return torch.autocast('cuda',dtype,enabled=dtype!=torch.float32)
def modulate(x,shift,scale):return x*(1+scale)+shift
