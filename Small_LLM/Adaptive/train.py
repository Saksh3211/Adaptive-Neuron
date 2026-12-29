import random

import numpy as np
import torch

from MLP.train import DEFAULTS, parse_args, train


def main() -> None:
    args = parse_args()
    if args.architecture not in (None, "adaptive"):
        raise SystemExit("Adaptive.train only supports the adaptive architecture.")
    args.architecture = "adaptive"
    seed = args.seed if args.seed is not None else DEFAULTS["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    train(args)


if __name__ == "__main__":
    main()
