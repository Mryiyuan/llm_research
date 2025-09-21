#!/usr/bin/env python3
# vs_softmax.py
import math, sys, json

def softmax_naive(x):
    """朴素 softmax：直接指数，易溢出"""
    exp = [math.e ** v for v in x]
    s = sum(exp)
    return [e / s for e in exp], s

def safe_softmax(x):
    """safe-softmax：先减 max"""
    m = max(x)
    exp = [math.e ** (v - m) for v in x]
    s = sum(exp)
    return [e / s for e in exp], s

def main():
    if len(sys.argv) > 1:
        x = json.loads(sys.argv[1])   # 命令行传列表 '[1,2,3]'
    else:
        x = [1000, 1001, 998, 1002]  # 默认大数

    print("input :", x)

    # 朴素版
    try:
        prob_n, s_n = softmax_naive(x)
        print("naive :", [round(p, 6) for p in prob_n])
        print("naive sum:", round(sum(prob_n), 6))
    except OverflowError:
        print("naive : *** OVERFLOW / NaN ***")

    # safe 版
    prob_s, s_s = safe_softmax(x)
    print("safe  :", [round(p, 6) for p in prob_s])
    print("safe sum :", round(sum(prob_s), 6))

if __name__ == "__main__":
    main()