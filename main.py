"""
main.py  –  Entry point
------------------------
Usage examples:

  # Quick run with synthetic data (no download needed)
  python main.py --synthetic

  # Download and train on real N-BaIoT dataset
  python main.py --download

  # Use already-downloaded real data
  python main.py

  # Run evaluation only (models must exist)
  python main.py --eval-only

  # Launch dashboard
  streamlit run dashboard/app.py
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(
        description="N-BaIoT Botnet Detection – Autoencoder + DNN (PyTorch)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--synthetic",        action="store_true",
                        help="Generate synthetic N-BaIoT data (fast, no download)")
    parser.add_argument("--n-synthetic",      type=int, default=2000,
                        help="Samples per class (synthetic mode)")
    parser.add_argument("--download",         action="store_true",
                        help="Download real N-BaIoT from UCI (~1 GB)")
    parser.add_argument("--ae-epochs",        type=int, default=None,
                        help="Override autoencoder training epochs")
    parser.add_argument("--clf-epochs",       type=int, default=None,
                        help="Override classifier training epochs")
    parser.add_argument("--skip-preprocess",  action="store_true",
                        help="Skip preprocessing (use saved .npy files)")
    parser.add_argument("--eval-only",        action="store_true",
                        help="Skip training; run full evaluation on saved models")
    parser.add_argument("--dashboard",        action="store_true",
                        help="Launch Streamlit dashboard after training")
    args = parser.parse_args()

    from config import AE_EPOCHS, CLF_EPOCHS

    ae_ep  = args.ae_epochs  or AE_EPOCHS
    clf_ep = args.clf_epochs or CLF_EPOCHS

    if args.eval_only:
        print("[main] Running evaluation only…")
        from src.evaluate import full_evaluation
        full_evaluation()
    else:
        from src.train import run
        run(
            use_synthetic   = args.synthetic,
            n_synthetic     = args.n_synthetic,
            download        = args.download,
            ae_epochs       = ae_ep,
            clf_epochs      = clf_ep,
            skip_preprocess = args.skip_preprocess,
        )
        # Also run full eval + plot generation
        from src.evaluate import full_evaluation
        full_evaluation()

    if args.dashboard:
        import subprocess
        print("\n[main] Launching Streamlit dashboard…")
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            os.path.join(os.path.dirname(__file__), "dashboard", "app.py"),
        ])


if __name__ == "__main__":
    main()
