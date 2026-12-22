from __future__ import annotations
import argparse
from agent.controller import run_research


def main():
    parser = argparse.ArgumentParser(description="StokesResearchAgent autonomous numerical research")
    parser.add_argument("--kappa", type=float, default=0.48, help="固定的较大 kappa，默认 0.48")
    parser.add_argument("--m", type=int, nargs="+", default=[2, 4, 8], help="每轮测试的 m 序列，默认 2 4 8")
    parser.add_argument("--rounds", type=int, default=5, help="智能体最多提出的候选轮数，不含基线")
    args = parser.parse_args()
    if not (0.0 < args.kappa < 0.5):
        parser.error("kappa 必须在 (0, 0.5) 内")
    if any(m < 1 for m in args.m):
        parser.error("m 必须为正整数")
    if args.rounds < 0:
        parser.error("rounds 不能为负数")
    run_research(sorted(set(args.m)), args.kappa, args.rounds)

if __name__ == "__main__":
    main()
