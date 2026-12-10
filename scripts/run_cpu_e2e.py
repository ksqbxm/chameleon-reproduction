from regression_runner import run


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    raise SystemExit(run("cpu", output_dir=parser.parse_args().output_dir))
