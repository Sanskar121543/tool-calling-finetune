import os

# Stops transformers from downloading and running extra GPU kernel code from the Hub.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
