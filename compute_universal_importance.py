"""
Compute universal identity-subspace importance from collected per-image z_importance vectors.

Usage:
  (1) Collect phase: Run attack on N images with mode 1 + --save_importance
      python demo.py --eps 0.02 --lam 0.0 --z_importance_mode 1 --save_importance --save_importance_dir ./output/collect

  (2) Compute universal importance:
      python compute_universal_importance.py --importance_dir ./output/collect/importance --output ./output/universal_importance.pt

  (3) Attack phase: Use precomputed universal importance (zero overhead)
      python demo.py --eps 0.02 --lam 0.0 --z_importance_mode 4 --universal_importance_path ./output/universal_importance.pt
"""
import os
import argparse
import torch
import glob
import numpy as np


def ascii_bar_chart(values, max_bars=64, title="", xlabel="", width=10):
    """Simple ASCII bar chart for terminal display."""
    lines = []
    if title:
        lines.append(title)
    n = len(values)
    # downsample if needed
    if n > max_bars:
        bins = np.linspace(0, n, max_bars + 1, dtype=int)
        x_vals = [(bins[i] + bins[i + 1]) // 2 for i in range(max_bars)]
        y_vals = [values[bins[i]:bins[i + 1]].mean() for i in range(max_bars)]
    else:
        x_vals = list(range(n))
        y_vals = list(values)

    max_val = max(y_vals) if max(y_vals) > 0 else 1
    for x, y in zip(x_vals, y_vals):
        bar_len = int(y / max_val * width)
        bar = '█' * bar_len + '░' * (width - bar_len)
        lines.append(f"  {x:4d} │{bar}│ {y:.3f}")
    if xlabel:
        lines.append(f"       {'─' * (width + 2)}")
        lines.append(f"       {xlabel}")
    return '\n'.join(lines)


def compute_universal_importance(importance_dir, output_path, top_k=20):
    """
    Load per-image importance vectors, average them, analyze consistency.
    """
    pt_files = sorted(glob.glob(os.path.join(importance_dir, '*.pt')))
    if len(pt_files) == 0:
        raise FileNotFoundError(f"No .pt files found in {importance_dir}")

    print(f"Found {len(pt_files)} importance vectors")

    imps = []
    for f in pt_files:
        imp = torch.load(f, map_location='cpu')
        if imp.dim() == 2:
            imp = imp.squeeze(0)
        imps.append(imp)

    imps = torch.stack(imps, dim=0)  # [N, 512]
    print(f"Stacked shape: {imps.shape}")

    # === Analysis ===
    mean_imp = imps.mean(dim=0)  # [512]
    std_imp = imps.std(dim=0)    # [512]

    # Normalize to mean=1
    mean_imp = mean_imp / (mean_imp.sum() + 1e-8) * imps.size(1)
    std_imp = std_imp / (std_imp.sum() + 1e-8) * imps.size(1)

    # Pearson correlation between all pairs (cross-image consistency)
    n_imgs = len(pt_files)
    correlations = []
    for i in range(n_imgs):
        for j in range(i + 1, n_imgs):
            corr = np.corrcoef(imps[i].numpy(), imps[j].numpy())[0, 1]
            correlations.append(corr)
    mean_corr = np.mean(correlations) if correlations else 0
    std_corr = np.std(correlations) if correlations else 0

    # Top dimensions
    sorted_imp, sorted_idx = torch.sort(mean_imp, descending=True)
    top_k_vals = sorted_imp[:top_k]
    top_k_idx = sorted_idx[:top_k]
    bottom_k_vals = sorted_imp[-top_k:]
    bottom_k_idx = sorted_idx[-top_k:]

    # Consistency: per-dimension coefficient of variation across images
    cv_per_dim = (std_imp / (mean_imp + 1e-8))  # lower = more consistent
    mean_cv = cv_per_dim.mean().item()

    print(f"\n{'='*60}")
    print(f"  Importance Consistency Analysis ({n_imgs} images)")
    print(f"{'='*60}")
    print(f"  Mean pairwise correlation:  {mean_corr:.4f} ± {std_corr:.4f}")
    print(f"  Mean CV across images:      {mean_cv:.4f} (lower = more consistent)")
    print(f"  Mean importance:            {mean_imp.mean():.4f} (should be ~1.0)")
    print(f"  Std of importance (dims):   {mean_imp.std():.4f}")
    print(f"  Max importance:             {sorted_imp[0]:.4f} (dim {sorted_idx[0].item()})")
    print(f"  Min importance:             {sorted_imp[-1]:.4f} (dim {sorted_idx[-1].item()})")

    print(f"\n  Top-{top_k} dimensions (high importance):")
    print(f"  {'Dim':>5}  {'Weight':>8}  {'CV':>8}")
    print(f"  {'─'*5}  {'─'*8}  {'─'*8}")
    for i in range(top_k):
        dim = top_k_idx[i].item()
        print(f"  {dim:5d}  {top_k_vals[i]:8.4f}  {cv_per_dim[dim]:8.4f}")

    print(f"\n  Bottom-{top_k} dimensions (low importance):")
    print(f"  {'Dim':>5}  {'Weight':>8}  {'CV':>8}")
    print(f"  {'─'*5}  {'─'*8}  {'─'*8}")
    for i in range(top_k):
        dim = bottom_k_idx[i].item()
        print(f"  {dim:5d}  {bottom_k_vals[i]:8.4f}  {cv_per_dim[dim]:8.4f}")

    # Correlation histogram (ASCII)
    corr_arr = np.array(correlations)
    bins = 10
    hist, bin_edges = np.histogram(corr_arr, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    max_hist = hist.max()
    print(f"\n  Pairwise Correlation Distribution:")
    for i in range(bins):
        bar = '█' * int(hist[i] / max_hist * 30) if max_hist > 0 else ''
        print(f"  {bin_centers[i]:5.3f} │{bar} {hist[i]}")

    # Decision
    print(f"\n{'='*60}")
    if mean_corr > 0.5:
        print(f"  ✓ Strong consistency (r={mean_corr:.3f} > 0.5)")
        print(f"  → Universal identity subspace IS empirically supported.")
    elif mean_corr > 0.3:
        print(f"  ~ Moderate consistency (r={mean_corr:.3f} > 0.3)")
        print(f"  → Universal subspace has some support. Try more images.")
    else:
        print(f"  ✗ Weak consistency (r={mean_corr:.3f} < 0.3)")
        print(f"  → Importance patterns may be image-specific.")
    print(f"{'='*60}")

    # Save universal importance
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    torch.save(mean_imp, output_path)
    print(f"\nUniversal importance saved to: {output_path}")

    return mean_imp, mean_corr


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--importance_dir', type=str, required=True,
                        help='directory containing per-image .pt importance files')
    parser.add_argument('--output', type=str, default='./output/universal_importance.pt',
                        help='output path for universal importance vector')
    parser.add_argument('--top_k', type=int, default=20,
                        help='number of top dimensions to report')
    args = parser.parse_args()

    compute_universal_importance(args.importance_dir, args.output, args.top_k)
