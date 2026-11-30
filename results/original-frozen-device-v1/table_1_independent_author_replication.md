# Independent-author replication

Primary cohort is original synthetic 25M E. Six checkpoint seeds and 160 identical held-out wiring pairs are shared across four isolated AI authors with two families each. Strict accuracy requires both unique digits to match the simulator. The intervals below separate seed and whole-pair uncertainty conditional on the tested wording families.

| Rendering | Strict accuracy | Device accuracy | Identical answers | Familiar minus wording | 95% seed interval | 95% pair interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| familiar | 100.00% | 100.00% | 0.00% | 0.00% | [0.00%, 0.00%] | [0.00%, 0.00%] |
| author_equal | 1.68% | 20.44% | 71.28% | 98.32% | [97.32%, 99.32%] | [98.03%, 98.59%] |
| A1F1 | 1.46% | 19.64% | 67.08% | 98.54% | [97.12%, 99.96%] | [97.81%, 99.17%] |
| A1F2 | 1.56% | 19.84% | 76.04% | 98.44% | [97.08%, 99.80%] | [97.60%, 99.17%] |
| A2F1 | 0.83% | 19.79% | 80.73% | 99.17% | [98.18%, 100.15%] | [98.54%, 99.69%] |
| A2F2 | 1.25% | 20.83% | 78.54% | 98.75% | [97.73%, 99.77%] | [98.02%, 99.38%] |
| A3F1 | 4.79% | 24.22% | 57.08% | 95.21% | [91.09%, 99.33%] | [93.85%, 96.46%] |
| A3F2 | 0.73% | 19.11% | 73.85% | 99.27% | [98.78%, 99.76%] | [98.75%, 99.79%] |
| A4F1 | 1.88% | 20.62% | 68.96% | 98.12% | [95.89%, 100.36%] | [97.19%, 98.96%] |
| A4F2 | 0.94% | 19.48% | 67.92% | 99.06% | [97.98%, 100.14%] | [98.44%, 99.58%] |
| A1 | 1.51% | 19.74% | 71.56% | 98.49% | [97.49%, 99.49%] | [97.92%, 99.01%] |
| A2 | 1.04% | 20.31% | 79.64% | 98.96% | [98.46%, 99.45%] | [98.54%, 99.38%] |
| A3 | 2.76% | 21.67% | 65.47% | 97.24% | [95.33%, 99.15%] | [96.51%, 97.92%] |
| A4 | 1.41% | 20.05% | 68.44% | 98.59% | [97.19%, 100.00%] | [98.02%, 99.11%] |

The locked replication criterion was **met**. The CSV includes motif-matched shuffle references, leave-one-author-out estimates and secondary 25M A, 25M C and 100M C behavior. The authors are isolated AI invocations.
