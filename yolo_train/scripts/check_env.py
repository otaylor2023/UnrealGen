#!/usr/bin/env python
"""Quick sanity check: print torch/ultralytics versions and GPU status."""
import torch
import ultralytics

print(f"ultralytics : {ultralytics.__version__}")
print(f"torch       : {torch.__version__}")
print(f"cuda build  : {torch.version.cuda}")
print(f"cuda avail  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"device      : {props.name} ({props.total_memory // 1024**2} MiB)")
else:
    print("device      : CPU only -- training will be very slow!")
