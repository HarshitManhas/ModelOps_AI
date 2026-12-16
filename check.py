import argparse
from engine import Engine, VERSIONS

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", choices=list(VERSIONS))
    args = parser.parse_args()
    run = Engine().evaluate(args.version)
    for row in run["rows"]:
        print("PASS" if row["ok"] else "FAIL", row["q"], "=>", row["answer"])
    print(f'{run["count"]}/{len(run["rows"])} checks passed')
    raise SystemExit(0 if run["passed"] else 1)
