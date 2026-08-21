import time
import torch
def main() -> None:
    print("PyTorch version:", torch.__version__)
    print("MPS built:", torch.backends.mps.is_built())
    print("MPS available:", torch.backends.mps.is_available())

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "Apple MPS is not available. Check the PyTorch installation."
        )

    device = torch.device("mps")

    size = 4096

    print(f"\nCreating {size}x{size} matrices on:", device)

    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # Warm-up
    _ = a @ b
    torch.mps.synchronize()

    start = time.perf_counter()

    c = a @ b

    # MPS execution is asynchronous, so synchronize before measuring.
    torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    print(f"Matrix multiplication completed in {elapsed:.4f} seconds")
    print("Result shape:", tuple(c.shape))


if __name__ == "__main__":
    main()