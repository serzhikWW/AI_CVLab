import torch, sys
print("python:", sys.executable)
print("torch:", torch.__version__)
print("compiled with CUDA:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())