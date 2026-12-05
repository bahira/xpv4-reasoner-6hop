# XPv4 6-hop reasoner

**Six-hop hetero-associative reasoning over 1M memories** on the XPv4 page
hierarchy, with a PHOTON (L2-only) baseline.

Each memory is a norm-8 key `K_t` paired with a value `V_t`. A hidden chain
`Node0 -> Node1 -> ... -> Node6` is planted (the key of hop `h` is `Node_h`, its
value is `Node_{h+1}`), and the query starts as a heavily corrupted cue of
`Node0`. At each hop the engine returns the softmax-weighted mean value, which
becomes the next query. The PHOTON baseline uses only the L2 chunk means.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 1,048,576 memories, each hop re-injects 15% noise:

| beta | edges found | final cos(XPv4, Node6) | time |
|---:|---:|---:|---:|
| 3.5 | **6 / 6** | 0.99998 | 30.04 ms |
| 5.5 | **6 / 6** | 0.99998 | 20.26 ms |

The PHOTON baseline fails at both (cos around -0.1 to +0.27). The higher beta
prunes more (fewer chunks opened) and is faster, but both recover the chain.

## Honest finding

The pasted claim was that beta = 3.5 **fails** at N=1M (`cos = -0.029`) and
beta = 5.5 is needed to lock `6/6`. That did **not** reproduce here: at both
betas the chain is recovered exactly, with the same final cosine as the
beta = 5.5 claim. The background memories are seeded per thread, and the
earlier failure came from a different (fixed-index) layout where planted edges
collided. So there is no demonstrated `beta_c(N)` phase transition in this run:
beta affects the pruning rate, not the correctness. The intermediate-hop
cosines are ~0.99 (a softmax mean, not a single vector), and the final hop is
0.99998.

## Honest limits

- Synthetic associative memory: the chain is planted as `K=Node_h`,
  `V=Node_{h+1}`, so the "reasoning" is nearest-neighbour retrieval of the
  planted node, not learned inference.
- No independent ground truth beyond the planted chain, and the PHOTON baseline
  is a weak comparison.
- The result is data-dependent (thread-seeded background).

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_reasoner_6hop.c -o xp_reasoner -lm
BETA=3.5 ./xp_reasoner
BETA=5.5 ./xp_reasoner
./xp_reasoner smoke
```

## License

MIT.
